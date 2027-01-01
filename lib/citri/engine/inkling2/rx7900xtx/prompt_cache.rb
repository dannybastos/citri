require 'digest'
require 'citri/prompt_cache'
require_relative 'base'
require_relative 'graph'
require_relative 'target'
require_relative 'sampling'
require_relative 'memory_budget'
require_relative 'dspark'
require_relative 'dspark_graph'

class Citri::Engine::Inkling2::RX7900XTX
  # The decode graph as the resident conversation of the core's prompt cache:
  # sessions that share a prompt prefix reuse the global K/V and the short-conv
  # state of their checkpoints, and a saved session (/slots) is this state.
  class PromptCache < Citri::PromptCache
    def initialize(model, vocab, capacity, special_ids: {}, gpu_index: nil, sessions: 4, ram_mib: 1024,
                   storage: :ram, graph: nil, prefill_batch: 1, kv_type: KVLayout::F16, taps: [],
                   draft: nil, draft_width: 4, draft_p_min: 0.0, dspark: nil, images: nil, slots: 1)
      super(capacity, sessions: sessions, ram_mib: ram_mib, storage: storage)
      @slots = MemoryBudget.resident_slots(slots)
      @model, @vocab, @gpu_index, @images = model, vocab, gpu_index, images
      @kv_type = KVLayout.normalize(kv_type)
      @vocab_unpadded = model.vocab_size_unpadded
      @model_end_id = special_ids['<|content_model_end_sampling|>']
      @graph = graph
      @draft_model = draft
      if @slots > 1 && @draft_model
        raise ArgumentError, 'slots > 1 with a DSpark draft is not supported yet'
      end
      @draft_width = Integer(draft_width)
      raise ArgumentError, "draft-width must be 2, 4 or 8, not #{@draft_width}" unless [2, 4, 8].include?(@draft_width)
      @draft_p_min = Float(draft_p_min)
      raise ArgumentError, 'draft-p-min must be between 0 and 1' unless @draft_p_min.finite? && @draft_p_min.between?(0.0, 1.0)
      if @draft_p_min.positive? && @draft_model && @draft_model.respond_to?(:has_confidence_head?) &&
         !@draft_model.has_confidence_head?
        raise ArgumentError, 'DSpark draft has no confidence head: set --draft-p-min 0'
      end
      @dspark_override = dspark
      @taps = if taps.empty? && @draft_model && @draft_model.respond_to?(:target_layers)
                @draft_model.target_layers.map(&:to_i).uniq.sort
              else
                taps.map(&:to_i).uniq.sort
              end
      @graph_options = {capacity: capacity, gpu_index: gpu_index, batch: prefill_batch, kv_type: @kv_type}
      @graph_options[:taps] = @taps unless @taps.empty?
      @graph_options[:slots] = @slots if @slots > 1
    end

    # Number of resident conversation slots (resident_sessions > 1 enables
    # the core PromptCache's slot: contract).
    def resident_sessions = @slots

    # What a saved session depends on: the model file and the state's layout.
    def fingerprint
      @files ||= [@model, @draft_model].compact.map do |model|
        next unless model.respond_to?(:path) && model.path && File.file?(model.path)
        "#{File.basename(model.path)} #{File.size(model.path)} #{Digest::SHA256.hexdigest(File.binread(model.path, 4 << 20))}"
      end.compact
      taps = @taps.empty? ? [] : ["taps #{@taps.join(',')}"]
      draft = @draft_model ? ["draft #{@draft_width} #{@draft_p_min}"] : []
      images = @images ? ["mmproj #{@images.fingerprint}"] : []
      (['Inkling2/RX7900XTX', "kv #{@kv_type}"] + taps + draft + images + @files + ["state #{state_bytes}"]).join('; ')
    end

    # Allocates the device state so that a context the card cannot hold fails
    # before the first request.
    def allocate(sampling) = bind(prepare_sampling(sampling, []), 0)

    def close
      super
    ensure
      @dspark&.close if @dspark.respond_to?(:close)
      @dspark = nil
      @graph&.close
      @graph = nil
    end

    private

    def graph
      @graph ||= Graph.new(@model, **@graph_options)
    end

    def dspark
      return @dspark_override if @dspark_override
      return nil unless @draft_model
      @dspark ||= DSparkGraph.new(@draft_model, target: @model, max_width: @draft_width, context_size: @capacity)
    end

    # The graphs stay on the device across requests; a new conversation starts
    # as a new Target on a clean device state (the short-conv history and the
    # rings of the previous one go), and the cache rewinds to a checkpoint when
    # it resumes a session.
    def bind(_sampling, _prompt_tokens, slot: 0)
      return if @target
      if @slots > 1
        @slots.times { |state| graph.restore_state(nil, slot: state) }
      else
        graph.restore_state(nil)
      end
      if (draft = dspark)
        draft.reset_state! if draft.respond_to?(:reset_state!)
        @drafter = draft
      else
        @drafter = nil
      end
      @target = Target.new(@graph, slots: @slots)
      @target.images = @images if @images
      @encode_pending = {}
    end

    def release_device
      @target = nil
      @encode_pending = {}
    end

    # Images are encoded before the prefill that reaches them; encoding is
    # neither prefill nor decode (excluded from timings). The flag is kept per
    # resident conversation slot (the core sets @slot before begin_prompt).
    def begin_prompt
      @encode_pending ||= {}
      @encode_pending[@slot] = true if @images
    end

    # Granularidade do yield_generation dentro de um segmento de prefill.
    PREFILL_SLICE = 512

    # Prefills ids[pos...stop], one token per decode step, injecting the
    # captured target features into the DSpark draft context. Between slices
    # the request lets another waiting request use the GPU (slot may change).
    def prefill_segment(ids, pos, stop, timings, slot: 0)
      @encode_pending ||= {}
      if @encode_pending.delete(slot)
        timings ? timings.excluded { @images.encode(ids, pos) } : @images.encode(ids, pos)
      end
      current = slot
      at = pos
      while at < stop
        chunk_stop = [at + PREFILL_SLICE, stop].min
        @target.prefill(ids.slice(at, chunk_stop - at), slot: current) do |first, n, taps|
          timings&.advance_prompt(n)
          inject_taps(taps, first, n)
        end
        at = chunk_stop
        current = yield_generation if at < stop
      end
    end

    # Steps the last prompt token and decodes up to limit tokens (speculative
    # DSpark path when a drafter is active).
    def decode(ids, _boundary, limit, sampling, seed, timings, slot: 0, &emit)
      rng = Random.new(seed)
      current = slot
      logits = @target.step(ids.last, slot: current)
      timings&.finish_prompt
      if @drafter && @target.taps_enabled? && @target.last_taps
        inject_taps(@target.last_taps, @target.position - 1, 1)
      end
      history = sampling.penalties? ? ids.last(Sampling::HISTORY + 1)[0...-1] : nil
      if @drafter
        eog = ->(id) { id == @model_end_id || Vocab.eog?(@vocab, id) }
        on_commit = ->(_target, pos, count, taps) { inject_taps(taps, pos, count) }
        decoder = DSparkDecoder.new(target: @target, draft: @drafter, vocab: @vocab_unpadded,
                                    model_end_id: @model_end_id, width: @draft_width,
                                    p_min: @draft_p_min, on_committed: on_commit)
        decoder.decode(logits, limit: limit, sampling: sampling, rng: rng, history: history,
                       timings: timings, eog: eog) { |id| yield id }
        timings&.record_drafts(decoder.proposed, decoder.accepted)
        return
      end
      generated = 0
      loop do
        id = sampling.sample_logits(logits, vocab: @vocab_unpadded, rng: rng, history: history,
                                    temperature: sampling.stream_temperature)
        timings&.record_token
        generated += 1
        break if id == @model_end_id || Vocab.eog?(@vocab, id)
        yield id
        break if limit && generated >= limit
        current = yield_generation
        history = (history + [id]).last(Sampling::HISTORY) if history
        logits = @target.step(id, slot: current)
      end
    end

    # Packs the captured target taps in draft target_layers order as
    # [rows][n_target][emb] F32 and injects them at position pos.
    def inject_taps(taps, pos, rows)
      draft = dspark
      return unless draft && taps && rows.positive?
      visits = @taps.empty? || !@taps.all? { |v| taps.key?(v) } ? taps.keys.sort : @taps
      return if visits.empty?
      first = taps.fetch(visits.first)
      emb_bytes = if draft.respond_to?(:embedding_length)
                    draft.embedding_length * 4
                  elsif @model.respond_to?(:embedding_length)
                    @model.embedding_length * 4
                  else
                    first.bytesize / rows
                  end
      features = +''.b
      rows.times do |r|
        visits.each { |v| features << taps.fetch(v).byteslice(r * emb_bytes, emb_bytes) }
      end
      draft.inject(features, pos, rows)
    end
  end
end
