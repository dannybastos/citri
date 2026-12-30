require_relative 'base'
require_relative 'native'

class Citri::Engine::Qwen4::RX7900XTX
  module Compute
    # The server owns these resources across requests. Release children before their device.
    class Lifetime
      def initialize = @cleanup = []
      def defer(&cleanup) = @cleanup << cleanup
      def close
        @cleanup.pop.call until @cleanup.empty?
      end
    end

    # Schedule modes: a kind (Kind, from compute.h) in the top 8 bits and a
    # subtype in the low 24.
    module Mode
      def self.of(kind, subtype = 0) = kind << 24 | subtype

      # 2^n rows; one row is the decode schedule.
      def self.prefill(rows) = of(Kind::PREFILL, exponent(rows))
      def self.inject(rows) = of(Kind::INJECT, exponent(rows))

      def self.verify(rows)
        return DECODE if rows == 1
        raise ArgumentError, "verification takes 2 to 8 rows, not #{rows}" unless rows.between?(2, 8)
        of(Kind::VERIFY, rows)
      end

      def self.commit(rows)
        raise ArgumentError, "commits take 1 to 8 rows, not #{rows}" unless rows.between?(1, 8)
        of(Kind::COMMIT, rows)
      end

      # The verifier's schedule space stays 13 widths (up to 4096 rows) even
      # though the C table is wider for the Inkling2 engine's loop passes.
      def self.exponent(rows)
        n = rows.bit_length - 1
        unless rows.positive? && rows == 1 << n && n < 13
          raise ArgumentError, "expected a power of two up to #{1 << 12} rows, not #{rows}"
        end
        n
      end

      DECODE = of(Kind::PREFILL)
      SAVE = of(Kind::SAVE)
      RESTORE = of(Kind::RESTORE)
      FEATURES = of(Kind::FEATURES)
      # Host checkpoints use compact staging. Absolute-position target KV stays on the GPU.
      STATE_OUT = of(Kind::STATE_OUT)
      STATE_IN = of(Kind::STATE_IN)
      NONE = of(Kind::NONE)
    end

    def self.record_state_transfers(ctx, ranges)
      [[Mode::STATE_OUT,:output],[Mode::STATE_IN,:input]].each do |mode,method|
        check(begin_extra(ctx, mode))
        ranges.each { |offset,words| public_send(method,ctx,offset*4,words*4) }
        check(finish(ctx))
      end
    end

    def self.read_state(arena, ranges)
      ranges.map { |offset,words| arena[offset*4,words*4] }
    end

    def self.write_state(arena, ranges, data)
      ranges.each_with_index do |(offset,words),i|
        arena[offset*4,words*4] = data ? data.fetch(i) : "\0" * (words*4)
      end
    end

    class TransferArena
      attr_reader :bytesize

      def initialize(ctx, ranges)
        @ctx = ctx
        spans = []
        ranges.sort.each do |start, length|
          finish = start + length
          if spans.empty? || start > spans.last.last
            spans << [start, finish]
          else
            spans.last[1] = [spans.last.last, finish].max
          end
        end
        bytes = spans.map { |start, finish| [4*start, 4*(finish-start)] }
        @bytesize = bytes.sum(&:last)
        Compute.check(Compute.compact_staging(ctx, bytes.flatten.pack('Q*'), bytes.size))
      end

      def [](offset, length) = pointer(offset,length)[0,length]

      def []=(offset, length, value)
        pointer(offset,length)[0,length] = value
      end

      # Validate the entire transfer span before a native producer writes into it.
      def pointer(offset, length)
        Compute.transfer_address(@ctx, offset, length)
      end
    end

    # VK_ERROR_OUT_OF_DEVICE_MEMORY: the arenas exceed the VRAM budget.
    OUT_OF_DEVICE_MEMORY = -2

    def self.check(status)
      raise 'GPU memory is full: lower --context-size or pass --disable-draft' if status == OUT_OF_DEVICE_MEMORY
      raise "Vulkan returned #{status}" unless status.zero?
    end

    # Cooperative matrix fragment layout: 0 = none (use scalar kernels),
    # 1 = RDNA3/gfx11, 2 = RDNA4/gfx12. CITRON_FORCE_SCALAR=1 opts out of
    # WMMA on any GPU, for debugging and as the rollback for the RDNA4 port.
    NATIVE_MATRIX_LAYOUT = method(:native_matrix_layout)
    NATIVE_PROBE_MATRIX_LAYOUT = method(:native_probe_matrix_layout)
    NATIVE_DEVICE_VRAM = method(:native_device_vram)
    NATIVE_PROBE_VRAM_TOTAL = method(:native_probe_vram_total)

    def self.matrix_layout(ctx)
      return 0 if ENV['CITRON_FORCE_SCALAR'] == '1'
      NATIVE_MATRIX_LAYOUT.call(ctx)
    end

    # Before graphs exist, query the selected GPU's fragment layout. The
    # scheduler needs it while building prompt schedules, before Compute.open.
    def self.probe_matrix_layout(gpu_index = nil)
      return 0 if ENV['CITRON_FORCE_SCALAR'] == '1'
      @matrix_layouts ||= {}
      @matrix_layouts[gpu_index] ||= begin
        NATIVE_PROBE_MATRIX_LAYOUT.call(gpu_index)
      rescue ArgumentError, RuntimeError
        # No Vulkan device (CPU-only graph diagnostics): keep the RDNA3
        # schedule; Compute.open will report the device error if it runs.
        1
      end
    end

    def self.vram_override
      value = ENV['CITRON_VRAM_BUDGET']
      value && value.match?(/\A[1-9]\d*\z/) ? value.to_i : nil
    end

    # Total device-local VRAM (all device-local heaps). CITRON_VRAM_BUDGET
    # overrides it in bytes, for debugging and for testing the sizing policy.
    def self.device_vram(ctx)
      vram_override || NATIVE_DEVICE_VRAM.call(ctx)
    end

    def self.vram_total(gpu_index = nil)
      override = vram_override
      return override if override
      @vram_totals ||= {}
      @vram_totals[gpu_index] ||= NATIVE_PROBE_VRAM_TOTAL.call(gpu_index)
    end

    # Family checks shared with src/compute.c's gpu_family().
    RDNA3_NAMES = /RX 7|PRO W7|NAVI3|GFX11/
    RDNA4_NAMES = /RX 9|R97|PRO R9|NAVI4|GFX12/

    def self.rdna3?(device_name) = RDNA3_NAMES.match?(device_name.to_s)
    def self.rdna4?(device_name) = RDNA4_NAMES.match?(device_name.to_s)
    def self.supported_radeon?(device_name) = rdna3?(device_name) || rdna4?(device_name)

    def self.open(bytes, shader, parent: nil, gpu_index: nil, profile_decode: false, host_table_bytes: 0, shared_buffers: 0, workspace_bytes: 0, lifetime: nil)
      raise RangeError unless bytes.between?(1, 2**32 - 1)
      handle = create(bytes, File.binread(shader), parent, profile_decode ? 1 : 0, host_table_bytes, shared_buffers, workspace_bytes, gpu_index)
      lifetime&.defer { free(handle) }
      begin
        yield handle, mapped(handle)
      ensure
        free(handle) unless lifetime
      end
    end
  end
end
