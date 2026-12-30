require_relative 'base'
require_relative 'gguf'

class Citri::Engine::Inkling2::RX7900XTX
  # Weight sizes and raw GGUF loading for the Inkling2 decode graph, plus the
  # CPU-side token embedding lookup (the BF16/Q8_0 table stays in system RAM).
  module Weights
    # type => [block_size, block_bytes]
    BLOCKS = {
      'F32' => [1, 4],
      'F16' => [1, 2],
      'BF16' => [1, 2],
      'Q8_0' => [32, 34],
      'IQ4_NL' => [32, 18],
      'Q2_0' => [64, 18],
      'Q4_K' => [256, 144],
      'Q5_K' => [256, 176],
      'Q6_K' => [256, 210],
      'IQ4_XS' => [256, 136],
      'IQ3_S' => [256, 110],
      'IQ3_XXS' => [256, 98],
      'IQ2_S' => [256, 82],
      'IQ2_XS' => [256, 74],
      'IQ2_XXS' => [256, 66],
      'IQ1_S' => [256, 50],
      'IQ1_M' => [256, 56]
    }.freeze

    module_function

    def row_bytes(type, cols)
      block, size = BLOCKS.fetch(type) { raise ArgumentError, "unsupported weight type #{type}" }
      raise ArgumentError, "columns #{cols} not divisible by #{block} for #{type}" unless cols % block == 0
      (cols / block) * size
    end

    def tensor_bytes(tensor)
      row_bytes(tensor.type, tensor.dims[0]) * tensor.dims.drop(1).reduce(1, :*)
    end

    def copy(io, tensor, buffer, byte_dest, bytes)
      io.seek(tensor.offset)
      chunk = 8 * 1024 * 1024
      done = 0
      while done < bytes
        n = [chunk, bytes - done].min
        data = io.read(n)
        raise EOFError unless data && data.bytesize == n
        buffer[byte_dest + done, n] = data
        done += n
      end
    end
  end

  # Token embedding lookup + token_embd_norm RMSNorm on the CPU.
  class Embedding
    def initialize(model)
      @model = model
      @embd = model.embedding_length
      @eps = model.arch('attention.layer_norm_rms_epsilon').to_f
      @tensor = model.tensors.fetch('token_embd.weight')
      @row_bytes = Weights.row_bytes(@tensor.type, @embd)
      norm = model.tensors.fetch('token_embd_norm.weight')
      @norm = File.open(model.path, 'rb') do |file|
        file.seek(norm.offset)
        data = file.read(@embd * 4)
        raise EOFError unless data && data.bytesize == @embd * 4
        data.unpack('e*')
      end
      @io = File.open(model.path, 'rb')
    end

    def lookup(token_id)
      raise RangeError, "token #{token_id} out of vocabulary" unless token_id >= 0 && token_id < @model.vocab_size_unpadded
      @io.seek(@tensor.offset + token_id * @row_bytes)
      raw = @io.read(@row_bytes)
      raise EOFError unless raw && raw.bytesize == @row_bytes
      x = decode(raw)
      sum = 0.0
      x.each { |v| sum += v * v }
      inv = 1.0 / Math.sqrt(sum / @embd + @eps)
      x.each_index { |i| x[i] = x[i] * inv * @norm[i] }
      x.pack('e*')
    end

    def close
      @io&.close
      @io = nil
    end

    private

    def half_to_float(bits)
      sign = (bits >> 15) & 1
      exp = (bits >> 10) & 0x1f
      frac = bits & 0x3ff
      value = if exp.zero?
                frac.zero? ? 0.0 : Math.ldexp(frac.to_f, -24)
              elsif exp == 31
                frac.zero? ? Float::INFINITY : Float::NAN
              else
                Math.ldexp(1.0 + frac / 1024.0, exp - 15)
              end
      sign == 1 ? -value : value
    end

    def decode(raw)
      case @tensor.type
      when 'Q8_0'
        out = Array.new(@embd)
        blocks = @embd / 32
        blocks.times do |b|
          off = b * 34
          d = half_to_float(raw.byteslice(off, 2).unpack1('S<'))
          qs = raw.byteslice(off + 2, 32).unpack('c*')
          32.times { |i| out[b * 32 + i] = d * qs[i] }
        end
        out
      when 'BF16'
        raw.unpack('S<*').map { |h| [h << 16].pack('L<').unpack1('e') }
      else
        raise ArgumentError, "unsupported token_embd type #{@tensor.type}"
      end
    end
  end
end
