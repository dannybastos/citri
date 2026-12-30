require 'digest'
require 'citri/prompt_cache'
require_relative 'base'
require_relative 'graph'
require_relative 'target'
require_relative 'sampling'

class Citri::Engine::Inkling2::RX7900XTX
  # The decode graph as the resident conversation of the core's prompt cache:
  # sessions that share a prompt prefix reuse the global K/V and the short-conv
  # state of their checkpoints, and a saved session (/slots) is this state.
  class PromptCache < Citri::PromptCache
    def initialize(model, vocab, capacity, special_ids: {}, gpu_index: nil, sessions: 4, ram_mib: 1024,
                   storage: :ram, graph: nil, prefill_batch: 1)
      super(capacity, sessions: sessions, ram_mib: ram_mib, storage: storage)
      @model, @vocab, @gpu_index = model, vocab, gpu_index
      @vocab_unpadded = model.vocab_size_unpadded
      @model_end_id = special_ids['<|content_model_end_sampling|>']
      @graph = graph
      @graph_options = {capacity: capacity, gpu_index: gpu_index, batch: prefill_batch}
    end

    # What a saved session depends on: the model file and the state's layout.
    def fingerprint
      @files ||= [@model].map do |model|
        "#{File.basename(model.path)} #{File.size(model.path)} #{Digest::SHA256.hexdigest(File.binread(model.path, 4 << 20))}"
      end
      (['Inkling2/RX7900XTX'] + @files + ["state #{state_bytes}"]).join('; ')
    end

    # Allocates the device state so that a context the card cannot hold fails
    # before the first request.
    def allocate(sampling) = bind(prepare_sampling(sampling, []), 0)

    def close
      super
    ensure
      @graph&.close
      @graph = nil
    end

    private

    def graph
      @graph ||= Graph.new(@model, **@graph_options)
    end

    # The graphs stay on the device across requests; a new conversation starts
    # as a new Target on a clean device state (the short-conv history and the
    # rings of the previous one go), and the cache rewinds to a checkpoint when
    # it resumes a session.
    def bind(_sampling, _prompt_tokens)
      return if @target
      graph.restore_state(nil)
      @target = Target.new(@graph)
    end

    def release_device
      @target = nil
    end

    # Prefills ids[pos...stop], one token per decode step.
    def prefill_segment(ids, pos, stop, timings)
      @target.prefill(ids.slice(pos, stop - pos)) { |_, n| timings&.advance_prompt(n) }
    end

    # Steps the last prompt token and decodes up to limit tokens.
    def decode(ids, _boundary, limit, sampling, seed, timings, &emit)
      rng = Random.new(seed)
      logits = @target.step(ids.last)
      timings&.finish_prompt
      history = sampling.penalties? ? ids.last(Sampling::HISTORY + 1)[0...-1] : nil
      generated = 0
      loop do
        id = sampling.sample_logits(logits, vocab: @vocab_unpadded, rng: rng, history: history,
                                    temperature: sampling.stream_temperature)
        timings&.record_token
        generated += 1
        break if id == @model_end_id || Vocab.eog?(@vocab, id)
        yield id
        break if limit && generated >= limit
        history = (history + [id]).last(Sampling::HISTORY) if history
        logits = @target.step(id)
      end
    end
  end
end
