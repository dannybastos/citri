require_relative 'base'

class Citri::Engine::Inkling2::RX7900XTX
  # Layout of the Inkling2 key/value cache for the two supported KV types.
  #
  # F16 (default, baseline): per slot and position the K and V vectors of the
  # 8 KV heads (8 * 128 = 1024 elements) are stored packed as half pairs, K
  # 512 words followed by V 512 words = 1024 words = 4096 bytes (4 KiB) per
  # slot/position. Eight global slots cost 32 KiB per token; the 40 SWA slots
  # keep a 1024-position ring (160 MiB of checkpoint state).
  #
  # Q8_0: each 32-element block follows ggml's block_q8_0 (int8 quants with one
  # fp16 scale d, dequantized as d * q), padded to a whole arena word:
  #   [d: fp16 2 B][qs[0..31]: int8 32 B][pad 2 B] = 34 B + 2 B = 36 B = 9 words.
  # A head of 128 elements is 4 blocks = 144 B = 36 words; K (8 heads) and V
  # (8 heads) are 288 words each, so a slot/position is 576 words = 2304 bytes
  # (K at words 0..287, V at words 288..575; block b of head h starts at word
  # h * 36 + b * 9 relative to its K/V half). Eight global slots cost
  # 8 * 2304 = 18432 bytes per token (56.25% of F16); the 40 SWA rings cost
  # 40 * 1024 * 2304 = 90 MiB of checkpoint state. The scale is stored per
  # 32-element block (per head and per 32 channels), never shared across
  # heads or positions. The 36-byte stride keeps every block word-aligned so
  # one workgroup thread can store a block without racing adjacent blocks.
  #
  # CONV_STATE_BYTES and the conv history offsets do not depend on the KV
  # type; only the per-slot ring/linear K/V allocations and their state ranges
  # change. The shaders implementing the layout are attn_prep_q8 (write) and
  # attn_split_q8 (read); attn_combine's Q8_0 records are the activation
  # quantization of the gated attention output and are independent of the KV
  # type.
  module KVLayout
    F16 = 'f16'.freeze
    Q8_0 = 'q8_0'.freeze
    TYPES = [F16, Q8_0].freeze

    N_HEAD_KV = 8
    HEAD_DIM = 128
    N_KV = N_HEAD_KV * HEAD_DIM

    # ggml block_q8_0: QK8_0 = 32 elements, 2-byte half scale + 32 int8.
    Q8_0_BLOCK = 32
    Q8_0_BLOCK_BYTES = 34
    Q8_0_BLOCK_STRIDE = 36
    Q8_0_BLOCK_WORDS = Q8_0_BLOCK_STRIDE / 4
    Q8_0_BLOCKS_PER_HEAD = HEAD_DIM / Q8_0_BLOCK
    Q8_0_HEAD_BYTES = Q8_0_BLOCKS_PER_HEAD * Q8_0_BLOCK_STRIDE
    Q8_0_HEAD_WORDS = Q8_0_HEAD_BYTES / 4
    Q8_0_K_WORDS = N_HEAD_KV * Q8_0_HEAD_WORDS
    Q8_0_V_WORDS = N_HEAD_KV * Q8_0_HEAD_WORDS
    Q8_0_KV_WORDS = Q8_0_K_WORDS + Q8_0_V_WORDS
    Q8_0_KV_BYTES = Q8_0_KV_WORDS * 4

    F16_HEAD_WORDS = HEAD_DIM / 2
    F16_K_WORDS = N_HEAD_KV * F16_HEAD_WORDS
    F16_V_WORDS = N_HEAD_KV * F16_HEAD_WORDS
    F16_KV_WORDS = F16_K_WORDS + F16_V_WORDS
    F16_KV_BYTES = F16_KV_WORDS * 4

    GLOBAL_SLOTS = 8
    SWA_SLOTS = 40
    TOTAL_SLOTS = 48
    RING = 1024
    CONV_STATE_BYTES = 48 * 3 * 6656 * 4

    module_function

    def normalize(type)
      name = type.to_s
      raise ArgumentError, "kv-type must be f16 or q8_0, not #{type.inspect}" unless TYPES.include?(name)
      name
    end

    def words_per_position(type)
      normalize(type) == Q8_0 ? Q8_0_KV_WORDS : F16_KV_WORDS
    end

    def bytes_per_position(type)
      words_per_position(type) * 4
    end

    def bytes_per_token(type, global_slots: GLOBAL_SLOTS)
      global_slots * bytes_per_position(type)
    end

    def head_words(type)
      normalize(type) == Q8_0 ? Q8_0_HEAD_WORDS : F16_HEAD_WORDS
    end

    def k_words(type)
      normalize(type) == Q8_0 ? Q8_0_K_WORDS : F16_K_WORDS
    end


    # Rotação Hadamard normalizada (H_128 / sqrt(128)) aplicada a Q e K das
    # camadas globais (físicas 5, 11, 17, 23; também nos slots de loop que
    # repetem essas camadas: 29, 35, 41, 47).
    #
    # Formulação: para cada cabeça de 128 dimensões, a transformação de Walsh-
    # Hadamard (7 estágios borboleta) é normalizada por 1/sqrt(128), de modo
    # que H^T H = I: (H q) · (H k) = q · k e ||H x|| = ||x||. Só Q e K são
    # rotacionados; V, R (bias relativo), sink, gate e attn_out ficam no
    # espaço original (não é preciso desrotacionar V; a soma ponderada das
    # cabeças de V independe da base de Q/K).
    #
    # Posição no bloco de atenção: a rotação é aplicada em attn_prep DEPOIS
    # dos clips L2 e do tau das camadas globais. Como o clip L2 depende da
    # norma (invariante à rotação) e o tau é um escalar linear, o resultado é
    # idêntico a rotacionar antes e reaplicar os mesmos fatores; manter os
    # clips antes preserva exatamente os limiares qk_clip/relative_clip já
    # observados no baseline. R (bias relativo) não é rotacionado e continua
    # sujeito a relative_clip normalmente. attn_split consome Q (qclip já
    # rotacionado) e K (gravado rotacionado no KV) com o mesmo fator
    # 1/sqrt(128) do score original; nenhuma mudança é necessária em
    # attn_split/attn_combine além da leitura do layout de KV. Prefill em
    # lote e decode usam o mesmo attn_prep por linha, portanto a rotação é
    # consistente entre escrita e leitura.
    #
    # A/B: desligada com CITRI_NO_HADAMARD=1; ligada em f16 com
    # CITRI_HADAMARD=1 (default: ligada apenas para kv_type q8_0).
    module HADAMARD
      SIZE = 128
      INV_SQRT_128 = 1.0 / Math.sqrt(SIZE)
      GLOBAL_LAYERS = [5, 11, 17, 23].freeze

      module_function

      def global_layer?(layer) = GLOBAL_LAYERS.include?(layer)

      # Transformada de Walsh-Hadamard normalizada (involutiva e ortogonal).
      def transform(values)
        raise ArgumentError, "hadamard requires #{SIZE} values, got #{values.size}" unless values.size == SIZE
        out = values.map(&:to_f)
        step = 1
        while step < SIZE
          offset = 0
          while offset < SIZE
            step.times do |i|
              a = out[offset + i]
              b = out[offset + i + step]
              out[offset + i] = a + b
              out[offset + i + step] = a - b
            end
            offset += step * 2
          end
          step *= 2
        end
        out.map { |v| v * INV_SQRT_128 }
      end
    end

    def swa_state_bytes(type, slots: SWA_SLOTS, ring: RING)
      slots * ring * bytes_per_position(type)
    end

    def state_bytes(type, swa_slots: SWA_SLOTS, ring: RING, total_slots: TOTAL_SLOTS)
      swa_state_bytes(type, slots: swa_slots, ring: ring) + total_slots * 3 * 6656 * 4
    end
  end
end
