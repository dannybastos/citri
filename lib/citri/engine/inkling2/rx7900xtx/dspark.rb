require_relative 'base'

class Citri::Engine::Inkling2::RX7900XTX
  # Speculative verification/acceptance loop for the DSpark draft. The target
  # verifies a block [anchor] + proposals in one batched pass (widths 2/4/8,
  # padded when confidence/limit yields fewer proposals); accepted proposals
  # are committed and emitted, the correction/bonus token from the target row
  # becomes the next anchor. Each emitted token is a draw of the target
  # distribution (greedy compares the exact argmax; sampled modes compare the
  # target draw with the proposal), so the output is identical to the
  # non-speculative path for greedy/temperature 0.
  class DSparkDecoder
    attr_reader :target, :draft, :width, :p_min, :vocab, :model_end_id,
                :rounds, :proposed, :accepted

    def initialize(target:, draft:, vocab:, model_end_id:, width: 4, p_min: 0.0, on_committed: nil)
      raise ArgumentError, "width must be 2, 4 or 8, not #{width.inspect}" unless [2, 4, 8].include?(width)
      p = Float(p_min)
      raise ArgumentError, 'draft p-min must be between 0 and 1' unless p.finite? && p.between?(0.0, 1.0)
      if p.positive? && draft.respond_to?(:model) && draft.model.respond_to?(:has_confidence_head?) &&
         !draft.model.has_confidence_head?
        raise ArgumentError, 'DSpark draft has no confidence head: set --draft-p-min 0'
      end
      @target = target
      @draft = draft
      @width = width
      @p_min = p
      @vocab = vocab
      @model_end_id = model_end_id
      @on_committed = on_committed
      @rounds = @proposed = @accepted = 0
    end

    # Decodes from the target logits after the prompt (first_logits), emitting
    # every generated token except the EOG/end token through the block. Calls
    # timings.record_token for each generated token (including EOG, as the
    # non-speculative Inkling2 loop does).
    def decode(first_logits, limit:, sampling:, rng:, history: nil, timings: nil, eog: nil, &emit)
      @timings = timings
      @emit = emit
      @eog = eog || ->(id) { id == model_end_id }
      @limit = limit
      @generated = 0
      @stopped = false
      anchor = sample_logits(first_logits, sampling, rng, history)
      live = emit_target(anchor)
      return result unless live
      history << anchor if history
      while live
        remaining = @limit ? @limit - @generated : nil
        return result if remaining && remaining <= 0
        proposals = propose(anchor, sampling, rng, remaining)
        if proposals.empty?
          logits = target.step(anchor)
          @on_committed&.call(target, target.position - 1, 1, target.respond_to?(:last_taps) ? target.last_taps : nil)
          next_id = sample_logits(logits, sampling, rng, history)
          live = emit_target(next_id)
          history << next_id if history && !@stopped
          break unless live
          anchor = next_id
          next
        end
        block = [anchor] + proposals.map { |p| p[:id] }
        vwidth = [2, 4, 8].find { |w| w >= block.size }
        raise ArgumentError, "block of #{block.size} tokens exceeds verify width 8" unless vwidth
        padded = block + Array.new(vwidth - block.size, 0)
        block_pos = target.position
        greedy_ids = if history.nil? && greedy_sampling?(sampling) &&
                        target.respond_to?(:greedy_verify?) && target.greedy_verify?
                       target.verify_greedy(padded)
                     end
        rows = greedy_ids ? nil : target.verify(padded)
        good = 0
        next_id = nil
        stop_token = nil
        accepted_ids = []
        proposals.each_with_index do |prop, i|
          if p_min.positive? && prop[:confidence] && prop[:confidence] < p_min
            next_id = greedy_ids ? greedy_ids[i] : sample_logits(rows[i], sampling, rng, history)
            break
          end
          target_id = greedy_ids ? greedy_ids[i] : sample_logits(rows[i], sampling, rng, history)
          if target_id == prop[:id]
            if @eog.call(prop[:id])
              stop_token = prop[:id]
              next_id = prop[:id]
              break
            end
            good += 1
            accepted_ids << prop[:id]
            history << prop[:id] if history
          else
            next_id = target_id
            break
          end
        end
        all_accepted = good == proposals.size && stop_token.nil?
        if all_accepted && (remaining.nil? || remaining > good)
          next_id = greedy_ids ? greedy_ids[proposals.size] : sample_logits(rows[proposals.size], sampling, rng, history)
        end
        commit_count = 1 + good
        # When the token limit is reached exactly at the last accepted
        # proposal, the non-speculative loop would stop before stepping it.
        commit_count -= 1 if all_accepted && remaining && remaining == good
        commits_taps = target.respond_to?(:verify_taps) ? target.verify_taps : nil
        target.commit(commit_count)
        @on_committed&.call(target, block_pos, commit_count, commits_taps)
        @rounds += 1
        @proposed += proposals.size
        @accepted += good
        accepted_ids.each do |id|
          live = emit_target(id)
          return result unless live
        end
        if stop_token
          emit_target(stop_token)
          break
        end
        if all_accepted
          return result if remaining && remaining <= good
          live = emit_target(next_id)
          history << next_id if history && !@stopped
          break unless live
          anchor = next_id
        else
          live = emit_target(next_id)
          history << next_id if history && !@stopped
          break unless live
          anchor = next_id
        end
      end
      result
    end

    private

    def result
      {rounds: @rounds, proposed: @proposed, accepted: @accepted}
    end

    def emit_target(id)
      @timings&.record_token
      @generated += 1
      if @eog.call(id)
        @stopped = true
        return false
      end
      yield_arg = @emit
      yield_arg.call(id) if yield_arg
      @limit.nil? || @generated < @limit
    end

    def propose(anchor, sampling, rng, remaining)
      return [] unless draft
      return [] if remaining && remaining <= 1
      temp = sampling.respond_to?(:stream_temperature) ? sampling.stream_temperature : nil
      temp ||= sampling.respond_to?(:temperature) ? sampling.temperature : 0.0
      width = remaining ? [@width, remaining].min : @width
      list = draft.propose(pos: target.position, anchor: anchor, width: width,
                           temperature: temp, rng: rng, top_k: 64, p_min: p_min)
      list = list.first([@width - 1, remaining || (@width - 1)].min)
      list.take_while { |p| p[:confidence].nil? || p[:confidence] >= p_min }
    end

    def sample_logits(logits, sampling, rng, history)
      temp = sampling.respond_to?(:stream_temperature) ? sampling.stream_temperature : nil
      sampling.sample_logits(logits, vocab: @vocab, rng: rng, history: history, temperature: temp)
    end

    def greedy_sampling?(sampling)
      temp = sampling.respond_to?(:stream_temperature) ? sampling.stream_temperature : nil
      temp = sampling.temperature if temp.nil?
      temp.to_f <= 0.0
    end
  end
end
