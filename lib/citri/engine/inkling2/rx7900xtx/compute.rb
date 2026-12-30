require_relative 'base'
require_relative 'native'

class Citri::Engine::Inkling2::RX7900XTX
  module Compute
    OUT_OF_DEVICE_MEMORY = -2

    # Schedule modes: a kind (Kind, from compute.h) in the top 8 bits and a
    # subtype in the low 24. The loop passes and the state reset are prefill
    # subtypes; the prompt cache's state copies have kinds of their own.
    module Mode
      def self.of(kind, subtype = 0) = kind << 24 | subtype
      DECODE = of(Kind::PREFILL)
      RESET = of(Kind::PREFILL, 3)
      STATE_OUT = of(Kind::STATE_OUT)
      STATE_IN = of(Kind::STATE_IN)
    end

    def self.check(status)
      raise 'GPU memory is full: lower --context-size' if status == OUT_OF_DEVICE_MEMORY
      raise "Vulkan returned #{status}" unless status.zero?
      nil
    end

    # Records the two schedules that copy the group's state ranges to the host
    # staging buffer (STATE_OUT) and back (STATE_IN), as the prompt cache's
    # snapshots do.
    def self.record_state_transfers(ctx, ranges)
      [[Mode::STATE_OUT, :output], [Mode::STATE_IN, :input]].each do |mode, method|
        check(begin_extra(ctx, mode))
        ranges.each { |offset, words| public_send(method, ctx, offset * 4, words * 4) }
        check(finish(ctx))
      end
    end

    # Host staging slices after compact_staging: only the recorded ranges stay.
    def self.read(ctx, word_offset, bytes)
      Compute.transfer_address(ctx, word_offset * 4, bytes)[0, bytes]
    end

    def self.write(ctx, word_offset, data)
      Compute.transfer_address(ctx, word_offset * 4, data.bytesize)[0, data.bytesize] = data
    end
  end
end
