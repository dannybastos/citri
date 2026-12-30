require_relative 'base'
require_relative 'graph'

class Citri::Engine::Inkling2::RX7900XTX
  # One conversation on the device: the decode graph plus the token history
  # that positions the next token, and the prompt cache's view of the state.
  # The K/V of the sliding-window slots is a ring read by position, so only the
  # global-attention K/V and the short-conv state are saved and restored.
  class Target
    attr_reader :tokens

    def initialize(graph)
      @graph = graph
      @tokens = []
    end

    def position = @tokens.size
    def state_bytes = @graph.state_bytes
    def kv_bytes(n) = @graph.kv_bytes(n)

    def transfer_kv(n, kv, stored_tokens = nil, from: 0)
      @graph.transfer_kv(n, kv, stored_tokens, from: from)
    end

    # Decodes one token at the current position and returns its logits.
    def step(id)
      logits = @graph.decode_token(id, position)
      @tokens << id
      logits
    end

    # Prefills ids in the graph's batches, reporting the prompt progress as
    # [first position, count] for each batch it takes.
    def prefill(ids)
      start = @tokens.size
      @graph.prefill(ids, start) { |first, count| yield(first, count) if block_given? }
      @tokens.concat(ids)
      nil
    end

    # [parts, meta]: the short-conv state of every slot.
    def snapshot
      [@graph.snapshot_state, nil]
    end

    # Restores the state a checkpoint holds (nil: all zeros, the fresh state)
    # and truncates the token history to position.
    def rewind(position, snapshot)
      @graph.restore_state(snapshot && snapshot.first)
      @tokens.slice!(position..)
      nil
    end
  end
end
