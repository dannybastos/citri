require_relative 'base'
require_relative 'native'

class Citri::Engine::Inkling2::RX7900XTX
  module Compute
    OUT_OF_DEVICE_MEMORY = -2

    # Schedule modes: a kind (Kind, from compute.h) in the top 8 bits and a
    # subtype in the low 24. The loop passes are prefill subtypes, 16 per
    # pass: pass * 16 + log2(rows), so subtype 0 is the single-token decode of
    # pass 0. 63 is the state reset; the state copies have kinds of their own.
    module Mode
      PASS_STRIDE = 16

      def self.of(kind, subtype = 0) = kind << 24 | subtype
      def self.subtype(mode) = mode & 0xffffff

      # The schedule of loop pass p for rows tokens (a power of two).
      def self.pass(pass, rows)
        n = rows.bit_length - 1
        unless rows.positive? && rows == 1 << n && n < PASS_STRIDE
          raise ArgumentError, "expected a power of two up to #{1 << (PASS_STRIDE - 1)} rows, not #{rows}"
        end
        of(Kind::PREFILL, pass * PASS_STRIDE + n)
      end

      DECODE = of(Kind::PREFILL)
      RESET = of(Kind::PREFILL, 63)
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
