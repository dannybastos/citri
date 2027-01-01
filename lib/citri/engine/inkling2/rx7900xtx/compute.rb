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

      # Resident conversation slots per slot stride (pass 0..2 * 16 + log2
      # rows for slot 0, then slot 1 at 64.., up to CITRI_SUBTYPES 256).
      SLOT_STRIDE = 64
      MAX_SLOTS = 4

      # The schedule of loop pass p for rows tokens (a power of two) in the
      # resident conversation slot.
      def self.pass(pass, rows, slot: 0)
        n = rows.bit_length - 1
        unless rows.positive? && rows == 1 << n && n < PASS_STRIDE
          raise ArgumentError, "expected a power of two up to #{1 << (PASS_STRIDE - 1)} rows, not #{rows}"
        end
        unless slot.is_a?(Integer) && slot >= 0 && slot < MAX_SLOTS
          raise ArgumentError, "slot must be an integer in 0...#{MAX_SLOTS}, not #{slot.inspect}"
        end
        subtype = slot * SLOT_STRIDE + pass * PASS_STRIDE + n
        raise ArgumentError, "subtype #{subtype} exceeds #{SUBTYPES}" if subtype >= SUBTYPES
        of(Kind::PREFILL, subtype)
      end

      # The state reset schedule of a resident slot.
      def self.reset(slot = 0)
        raise ArgumentError, "slot must be an integer in 0...#{MAX_SLOTS}, not #{slot.inspect}" unless slot.is_a?(Integer) && slot >= 0 && slot < MAX_SLOTS
        of(Kind::PREFILL, slot * SLOT_STRIDE + 63)
      end

      def self.reset?(mode)
        kind(mode) == Kind::PREFILL && (subtype(mode) % SLOT_STRIDE) == 63
      end

      # State transfer schedules of a resident slot (full state or the
      # verification-only conv ranges).
      def self.state_out(slot: 0, verify: false)
        of(Kind::STATE_OUT, (verify ? 32 : 0) + slot)
      end

      def self.state_in(slot: 0, verify: false)
        of(Kind::STATE_IN, (verify ? 32 : 0) + slot)
      end

      def self.kind(mode) = mode >> 24
      def self.slot(mode) = subtype(mode) / SLOT_STRIDE

      DECODE = of(Kind::PREFILL)
      RESET = of(Kind::PREFILL, 63)
      STATE_OUT = of(Kind::STATE_OUT)
      STATE_IN = of(Kind::STATE_IN)
      # Subtype 32 transfers only the conv/rollback ranges for verification.
      STATE_OUT_VERIFY = of(Kind::STATE_OUT, 32)
      STATE_IN_VERIFY = of(Kind::STATE_IN, 32)
    end

    def self.check(status)
      raise 'GPU memory is full: lower --context-size' if status == OUT_OF_DEVICE_MEMORY
      raise "Vulkan returned #{status}" unless status.zero?
      nil
    end

    # Cooperative matrix fragment layout: 0 = none (chunk kernels), 1 =
    # RDNA3/gfx11, 2 = RDNA4/gfx12 (diagnostics/wmma-layout-probe, see
    # rdna4-port-analysis.md §2b). CITRON_FORCE_SCALAR=1 opts out of WMMA on
    # any GPU (rollback and A/B).
    NATIVE_MATRIX_LAYOUT = method(:native_matrix_layout)
    NATIVE_PROBE_MATRIX_LAYOUT = method(:native_probe_matrix_layout)

    def self.matrix_layout(ctx)
      return 0 if ENV['CITRON_FORCE_SCALAR'] == '1'
      NATIVE_MATRIX_LAYOUT.call(ctx)
    end

    def self.probe_matrix_layout(gpu_index = nil)
      return 0 if ENV['CITRON_FORCE_SCALAR'] == '1'
      @matrix_layouts ||= {}
      @matrix_layouts[gpu_index] ||= begin
        NATIVE_PROBE_MATRIX_LAYOUT.call(gpu_index)
      rescue ArgumentError, RuntimeError
        0
      end
    end

    # Records the two schedules that copy the group's state ranges to the host
    # staging buffer (STATE_OUT) and back (STATE_IN), as the prompt cache's
    # snapshots do.
    def self.record_state_transfers(ctx, ranges, modes: nil)
      modes ||= [[Mode::STATE_OUT, :output], [Mode::STATE_IN, :input]]
      modes.each do |mode, method|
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
