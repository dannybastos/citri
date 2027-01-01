require_relative 'base'
require_relative 'graph'

class Citri::Engine::Inkling2::RX7900XTX
  # One or more conversations on the device, one per resident slot: the decode
  # graph plus the token history that positions the next token, and the prompt
  # cache's view of the state. The K/V of the sliding-window slots is a ring
  # read by position, so only the global-attention K/V and the short-conv
  # state are saved and restored. With several slots, every call about a
  # conversation takes slot: (the core's PromptCache contract).
  class Target
    attr_reader :slots

    def initialize(graph, slots: 1)
      @graph = graph
      @slots = slots
      @tokens_by_slot = Array.new(slots) { [] }
      @pending_verify = Array.new(slots)
      @last_taps = Array.new(slots)
      @verify_taps = Array.new(slots)
    end

    def tokens(slot: 0) = @tokens_by_slot.fetch(slot)
    def last_taps(slot: 0) = @last_taps.fetch(slot)
    def verify_taps(slot: 0) = @verify_taps.fetch(slot)
    def position(slot: 0) = tokens(slot: slot).size
    def state_bytes = @graph.state_bytes
    def kv_bytes(n) = @graph.kv_bytes(n)

    # The vision encoder that resolves negative (image) token IDs into input
    # rows; forwarded to the graph (no-op for fakes without it).
    def images=(images)
      @graph.images = images if @graph.respond_to?(:images=)
    end

    def images = @graph.images if @graph.respond_to?(:images)

    def transfer_kv(n, kv, stored_tokens = nil, from: 0, slot: 0)
      if @slots > 1
        @graph.transfer_kv(n, kv, stored_tokens, from: from, slot: slot)
      else
        @graph.transfer_kv(n, kv, stored_tokens, from: from)
      end
    end

    # Decodes one token at the current position and returns its logits.
    def step(id, slot: 0)
      raise 'pending verification' if @pending_verify[slot]
      logits = @graph.decode_token(id, position(slot: slot), **slot_option(slot))
      tokens(slot: slot) << id
      @last_taps[slot] = taps_enabled? ? @graph.read_taps(1) : nil
      logits
    end

    def taps_enabled?
      @graph.respond_to?(:taps_enabled?) && @graph.taps_enabled?
    end

    def read_taps(rows = 1)
      raise 'taps not enabled' unless taps_enabled?
      @graph.read_taps(rows)
    end

    def pending_verification?(slot: 0) = !@pending_verify[slot].nil?

    # Verifies a block of 2/4/8 input ids in one target batch; returns the
    # logits rows AFTER each input and keeps the pending prefix for commit.
    def verify(ids, slot: 0)
      raise 'pending verification' if @pending_verify[slot]
      rows = @graph.verify_tokens(ids, position(slot: slot), **slot_option(slot))
      @pending_verify[slot] = ids.dup
      @verify_taps[slot] = taps_enabled? ? @graph.read_taps(ids.size) : nil
      rows
    end

    def greedy_verify?
      @graph.respond_to?(:verify_tokens_argmax)
    end

    # Greedy verification: returns the target argmax token id per row (no
    # full logits readback); same pending/commit contract as #verify.
    def verify_greedy(ids, slot: 0)
      raise 'pending verification' if @pending_verify[slot]
      ids_out = @graph.verify_tokens_argmax(ids, position(slot: slot), **slot_option(slot))
      @pending_verify[slot] = ids.dup
      @verify_taps[slot] = taps_enabled? ? @graph.read_taps(ids.size) : nil
      ids_out
    end

    def commit(count, slot: 0)
      pending = @pending_verify[slot] || raise('no pending verification')
      raise RangeError, "invalid accepted count #{count.inspect}" unless count.is_a?(Integer) && count.between?(0, pending.size)
      @graph.commit_tokens(count, **slot_option(slot))
      tokens(slot: slot).concat(pending.first(count))
      @pending_verify[slot] = nil
      @verify_taps[slot] = nil
      nil
    end

    # Prefills ids in the graph's batches, reporting the prompt progress as
    # [first position, count] for each batch it takes.
    def prefill(ids, slot: 0)
      raise 'pending verification' if @pending_verify[slot]
      start = position(slot: slot)
      @graph.prefill(ids, start, **slot_option(slot)) do |first, count|
        taps = taps_enabled? ? @graph.read_taps(count) : nil
        yield(first, count, taps) if block_given?
      end
      tokens(slot: slot).concat(ids)
      nil
    end

    # [parts, meta]: the short-conv state of every slot of this conversation.
    def snapshot(slot: 0)
      raise 'pending verification' if @pending_verify[slot]
      [@graph.snapshot_state(**slot_option(slot)), nil]
    end

    # Restores the state a checkpoint holds (nil: all zeros, the fresh state)
    # and truncates the token history to position.
    def rewind(position, snapshot, slot: 0)
      raise 'pending verification' if @pending_verify[slot]
      @graph.restore_state(snapshot && snapshot.first, **slot_option(slot))
      tokens(slot: slot).slice!(position..)
      @last_taps[slot] = nil
      @verify_taps[slot] = nil
      nil
    end

    private

    # Engines with a single slot keep the historical calls without slot:.
    def slot_option(slot)
      @slots > 1 ? {slot: slot} : {}
    end
  end
end
