require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/rx7900xtx/memory_budget'

# US-01.1 / US-01.3 — layout e orçamento do KV Q8_0.
# Layout Q8_0 do KV (bloco ggml block_q8_0: half d + 32 int8, alinhado a
# palavra com 2 bytes de padding por bloco -> 36 bytes = 9 words):
#   head (128 elems) = 4 blocos = 144 bytes = 36 words
#   K (8 heads) = 288 words; V (8 heads) = 288 words; posição = 576 words = 2304 B
# O layout F16 atual é 1024 words = 4096 B por posição (K 512 + V 512 words).
class Inkling2KvQ8LayoutTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def layout
    assert Q.const_defined?(:KVLayout), 'KVLayout (especificação do layout de KV) ausente'
    Q::KVLayout
  end

  def test_q8_0_block_head_and_position_layout
    l = layout
    assert_equal 32, l::Q8_0_BLOCK
    assert_equal 34, l::Q8_0_BLOCK_BYTES
    assert_equal 36, l::Q8_0_BLOCK_STRIDE
    assert_equal 9, l::Q8_0_BLOCK_WORDS
    assert_equal 4, l::Q8_0_BLOCKS_PER_HEAD
    assert_equal 36, l::Q8_0_HEAD_WORDS
    assert_equal 288, l::Q8_0_K_WORDS
    assert_equal 288, l::Q8_0_V_WORDS
    assert_equal 576, l::Q8_0_KV_WORDS
    assert_equal 2304, l::Q8_0_KV_BYTES
    assert_equal 576, l.words_per_position('q8_0')
    assert_equal 2304, l.bytes_per_position('q8_0')
    assert_equal 1024, l.words_per_position('f16')
    assert_equal 4096, l.bytes_per_position('f16')
  end

  def test_kv_global_per_token_and_swa_state_for_both_types
    l = layout
    assert_equal 8 * 4096, l.bytes_per_token('f16')
    assert_equal 8 * 2304, l.bytes_per_token('q8_0')
    assert_equal 40 * 1024 * 4096, l.swa_state_bytes('f16')
    assert_equal 40 * 1024 * 2304, l.swa_state_bytes('q8_0')
    assert_equal 48 * 3 * 6656 * 4, l::CONV_STATE_BYTES
    assert_equal l.swa_state_bytes('q8_0') + l::CONV_STATE_BYTES, l.state_bytes('q8_0')
    assert_equal l.swa_state_bytes('f16') + l::CONV_STATE_BYTES, l.state_bytes('f16')
    assert_equal ['f16', 'q8_0'], l::TYPES
    assert_equal 'q8_0', l.normalize('q8_0')
    assert_equal 'f16', l.normalize('f16')
    assert_raises(ArgumentError) { l.normalize('bogus') }
  end
end

require_relative '../lib/citri/engine/inkling2/rx7900xtx/compute'

# Kernel tests: gravação (attn_prep_q8) e leitura (attn_split_q8) do KV Q8_0
# contra a dequantização de referência do bloco ggml_Q8_0.
class Inkling2KvQ8KernelTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  C = Q::Compute
  L = Q::KVLayout

  HEAD_DIM = 128
  N_HEAD = 24
  N_HEAD_KV = 8
  N_REL = 16
  RING = 1024

  def f16_bits(value)
    bits = [value.to_f].pack('e').unpack1('L<')
    sign = (bits >> 16) & 0x8000
    exp = ((bits >> 23) & 0xff) - 127 + 15
    frac = (bits & 0x7fffff) >> 13
    if exp <= 0
      sign
    elsif exp >= 31
      sign | 0x7c00
    else
      sign | (exp << 10) | frac
    end
  end

  def f16_of(bits)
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

  # Bloco Q8_0 de referência: half d + 32 int8 + 2 B padding = 36 B.
  def q8_block_expected(values)
    amax = values.map(&:abs).max
    d = amax / 127.0
    inv = amax.positive? ? 127.0 / amax : 0.0
    qs = values.map { |v| (v * inv).clamp(-127.0, 127.0).round }
    [d, qs]
  end

  def q8_block_bytes(values)
    d, qs = q8_block_expected(values)
    [f16_bits(d)].pack('S<') + qs.pack('c*') + "\0\0"
  end

  def q8_bytes(values)
    values.each_slice(32).map { |slice| q8_block_bytes(slice) }.join
  end

  def decode_q8_region(bytes, elements)
    out = []
    (0...elements).each_slice(32) do |slice|
      block = bytes.byteslice((slice.first / 32) * 36, 36)
      d = f16_of(block.byteslice(0, 2).unpack1('S<'))
      qs = block.byteslice(2, 32).unpack('c*')
      out.concat(qs.map { |q| d * q })
    end
    out
  end

  def assert_q8_matches(expected, bytes, label, rel_tol: 0.02)
    assert_equal expected.size / 32 * 36, bytes.bytesize, "#{label}: tamanho em bytes"
    bytes.bytesize.times do |b|
      next unless (b % 36) >= 34
      assert_equal 0, bytes.getbyte(b), "#{label}: padding do bloco #{b / 36} byte #{b % 36}"
    end
    got = decode_q8_region(bytes, expected.size)
    amax = expected.map(&:abs).max
    tol = rel_tol * amax + 1e-4
    worst = expected.each_index.map { |i| (expected[i] - got[i]).abs }.max
    assert_operator worst, :<=, tol, "#{label}: erro de quantização #{worst} > #{tol}"
  end

  def run_kernel(shader_name, words, params, groups, output_offset:, output_bytes:, fill:)
    path = File.join(Q::ROOT, 'build/inkling2', "#{shader_name}.spv")
    assert File.file?(path), "shader #{shader_name}.spv não compilado em #{path}"
    ctx = C.create(words * 4, File.binread(path), nil, 0, 0, 0, 0, nil)
    fill.call(C.mapped(ctx))
    C.upload(ctx)
    range = [0, words * 4]
    C.compact_staging(ctx, range.pack('Q*'), 1)
    C.inputs(ctx, [range])
    C.record(ctx, 0, params.pack('L16'), groups)
    C.output(ctx, output_offset * 4, output_bytes)
    C.finish(ctx)
    status = C.run(ctx)
    data = status.zero? ? C.read(ctx, output_offset, output_bytes) : nil
    C.free(ctx)
    assert_equal 0, status, "#{shader_name}: Vulkan status #{status}"
    data
  end

  def test_attn_prep_q8_writes_ggml_q8_blocks_in_swa_ring_and_global
    rng = Random.new(7)
    qraw = Array.new(N_HEAD * HEAD_DIM) { rng.rand(-0.5..0.5) }
    kconv = Array.new(N_HEAD_KV * HEAD_DIM) { rng.rand(-0.5..0.5) }
    vconv = Array.new(N_HEAD_KV * HEAD_DIM) { rng.rand(-0.5..0.5) }
    rraw = Array.new(N_HEAD * N_REL) { rng.rand(-0.5..0.5) }
    # RMSNorm do V sem peso (referência CPU).
    vnorm = vconv.each_slice(HEAD_DIM).flat_map do |head|
      inv = 1.0 / Math.sqrt(head.sum { |x| x * x } / HEAD_DIM + 1.0e-6)
      head.map { |x| x * inv }
    end

    [[0, RING + 3, 3], [1, 3, 3]].each do |tau_mode, pos_value, stored_idx|
      words = 0
      qraw_off = words; words += qraw.size
      qclip_off = words; words += qraw.size
      kconv_off = words; words += kconv.size
      kclip_off = words; words += kconv.size
      vconv_off = words; words += vconv.size
      vnorm_off = words; words += vnorm.size
      rraw_off = words; words += rraw.size
      rclip_off = words; words += rraw.size
      pos_off = words; words += 1
      tau_off = tau_mode == 1 ? words : 0
      words += 1 if tau_mode == 1
      kv_base = words; words += RING * L::Q8_0_KV_WORDS

      fill = lambda do |buf|
        buf[qraw_off * 4, qraw.pack('e*').bytesize] = qraw.pack('e*')
        buf[kconv_off * 4, kconv.pack('e*').bytesize] = kconv.pack('e*')
        buf[vconv_off * 4, vconv.pack('e*').bytesize] = vconv.pack('e*')
        buf[rraw_off * 4, rraw.pack('e*').bytesize] = rraw.pack('e*')
        buf[pos_off * 4, 4] = [pos_value].pack('L<')
        buf[tau_off * 4, 4] = [1.0].pack('e') if tau_mode == 1
      end
      params = [qraw_off, qclip_off, 0, kconv_off, kclip_off, vconv_off, vnorm_off,
                rraw_off, rclip_off, 0, kv_base, pos_off, [22.6274166].pack('e').unpack1('L<'),
                [8.0].pack('e').unpack1('L<'), tau_off, [1.0e-6].pack('e').unpack1('L<')]
      groups = (qraw.size / HEAD_DIM) * 2 # só precisa gravar as tarefas q/k/v/r da linha 0
      groups = 64
      data = run_kernel('attn_prep_q8', words, params, groups,
                        output_offset: kv_base + stored_idx * L::Q8_0_KV_WORDS,
                        output_bytes: L::Q8_0_KV_BYTES, fill: fill)
      kraw = kconv.each_slice(HEAD_DIM).flat_map(&:itself)
      stored = data
      # K ocupa words 0..287 (1152 B), V words 288..575 (1152 B).
      k_stored = stored.byteslice(0, L::Q8_0_K_WORDS * 4)
      v_stored = stored.byteslice(L::Q8_0_K_WORDS * 4, L::Q8_0_V_WORDS * 4)
      assert_q8_matches(kraw, k_stored, "SWA/global K tau=#{tau_mode}")
      assert_q8_matches(vnorm, v_stored, "SWA/global V tau=#{tau_mode}")
    end
  end

  def test_attn_split_q8_reads_q8_kv_and_matches_dequantized_attention
    rng = Random.new(11)
    n_keys = 4
    pos_value = n_keys - 1
    q = Array.new(N_HEAD * HEAD_DIM) { rng.rand(-0.5..0.5) }
    rcur = Array.new(N_HEAD * N_REL) { rng.rand(-0.5..0.5) }
    rel_bias = Array.new(1024 * N_REL, 0.0)
    sinks = Array.new(N_HEAD, 0.0)
    k_heads = Array.new(n_keys) { Array.new(N_HEAD_KV * HEAD_DIM) { rng.rand(-0.5..0.5) } }
    v_heads = Array.new(n_keys) { Array.new(N_HEAD_KV * HEAD_DIM) { rng.rand(-0.5..0.5) } }
    k_bytes = k_heads.map { |row| row.each_slice(HEAD_DIM).map { |head| q8_bytes(head) }.join }
    v_bytes = v_heads.map { |row| row.each_slice(HEAD_DIM).map { |head| q8_bytes(head) }.join }

    words = 0
    q_off = words; words += q.size
    rcur_off = words; words += rcur.size
    rel_off = words; words += rel_bias.size
    sinks_off = words; words += sinks.size
    pos_off = words; words += 1
    kv_base = words; words += n_keys * L::Q8_0_KV_WORDS
    partials = words
    n_split = 1
    words += N_HEAD * n_split * 130
    rel_off = 0 # extent 0: bias relativo não é lido

    fill = lambda do |buf|
      buf[q_off * 4, q.pack('e*').bytesize] = q.pack('e*')
      buf[rcur_off * 4, rcur.pack('e*').bytesize] = rcur.pack('e*')
      buf[sinks_off * 4, sinks.pack('e*').bytesize] = sinks.pack('e*')
      buf[pos_off * 4, 4] = [pos_value].pack('L<')
      n_keys.times do |p|
        at = (kv_base + p * L::Q8_0_KV_WORDS) * 4
        buf[at, k_bytes[p].bytesize] = k_bytes[p]
        buf[at + L::Q8_0_K_WORDS * 4, v_bytes[p].bytesize] = v_bytes[p]
      end
    end
    params = [q_off, rcur_off, 0, sinks_off, kv_base, pos_off, 0, N_HEAD, N_HEAD_KV, HEAD_DIM,
              0, N_REL, n_split, partials]
    params.fill(0, params.size...16)
    data = run_kernel('attn_split_q8', words, params, N_HEAD * n_split,
                      output_offset: partials, output_bytes: N_HEAD * n_split * 130 * 4, fill: fill)
    floats = data.unpack('e*')

    N_HEAD.times do |h|
      kvh = h / 3
      # Referência: dequantização exata dos bytes Q8_0 gravados no KV.
      k_deq = k_bytes.map do |bytes|
        per_head = L::Q8_0_HEAD_WORDS * 4
        decode_q8_region(bytes.byteslice(kvh * per_head, per_head), HEAD_DIM)
      end
      v_deq = v_bytes.map do |bytes|
        per_head = L::Q8_0_HEAD_WORDS * 4
        decode_q8_region(bytes.byteslice(kvh * per_head, per_head), HEAD_DIM)
      end
      qh = q[h * HEAD_DIM, HEAD_DIM]
      scores = n_keys.times.map do |p|
        dot = HEAD_DIM.times.sum { |d| qh[d] * k_deq[p][d] }
        dot * 0.08838834764831845
      end
      # O sink (logit 0) entra como máximo inicial e denominador em attn_split.
      m = [0.0, *scores].max
      exps = scores.map { |s| Math.exp(s - m) }
      l = Math.exp(-m) + exps.sum
      # attn_split devolve o acumulador não normalizado (o combine divide por l).
      expected = HEAD_DIM.times.map do |d|
        n_keys.times.sum { |p| exps[p] * v_deq[p][d] }
      end
      base = h * n_split * 130
      got_m = floats[base]
      got_l = floats[base + 1]
      got_acc = floats[(base + 2), HEAD_DIM]
      assert_in_delta m, got_m, 1e-5, "head #{h}: max"
      assert_in_delta l, got_l, 1e-4 * [l, 1.0].max, "head #{h}: soma exp"
      rel = Math.sqrt(expected.each_index.sum { |d| (expected[d] - got_acc[d]) ** 2 } /
                      expected.sum { |v| v * v })
      assert_operator rel, :<, 0.02, "head #{h}: relL2 do accum #{rel}"
    end
  end
end

require_relative '../lib/citri/engine/inkling2/rx7900xtx/graph'
require 'tempfile'

# US-01.1/CA-2 — Graph: alocação/estado, kv_bytes e transfer_kv cientes do tipo.
class Inkling2KvGraphTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  L = Q::KVLayout

  FakeGroup = Struct.new(:ctx, :bases, :scratch) do
    def kv_base(slot) = bases.fetch(slot)
    def kv_scratch = [scratch, 1024]
  end

  def graph_for(type)
    g = Q::Graph.allocate
    g.instance_variable_set(:@kv_type, type)
    g.instance_variable_set(:@kv_words, L.words_per_position(type))
    g
  end

  def test_graph_kv_bytes_follow_kv_type
    g8 = graph_for('q8_0')
    g8.instance_variable_set(:@global_kv_slots, Array.new(8) { :slot })
    assert_equal 8 * 3 * 2304, g8.kv_bytes(3)
    assert_equal 8 * 7 * 2304, g8.kv_bytes(7)

    g16 = graph_for('f16')
    g16.instance_variable_set(:@global_kv_slots, Array.new(8) { :slot })
    assert_equal 8 * 3 * 4096, g16.kv_bytes(3)
  end

  def test_transfer_kv_uses_q8_stride_and_offsets_for_ram_and_file
    g = graph_for('q8_0')
    groups = [(FakeGroup.new(:c0, {5 => 100}, 200)), (FakeGroup.new(:c1, {11 => 300}, 250))]
    g.instance_variable_set(:@global_kv_slots, [[groups[0], 5], [groups[1], 11]])
    calls = []
    stub = lambda do |ctx, device, scratch, chunk, bytes, data, position, upload|
      calls << [ctx, device, scratch, chunk, bytes, data, position, upload]
      upload ? data : ("\0" * bytes)
    end
    Q::Compute.stub(:transfer_kv, stub) do
      g.transfer_kv(3, [], from: 1)
      assert_equal 2, calls.size
      assert_equal [(:c0), (100 + 1 * 576) * 4, 200 * 4, 4096, 2 * 2304, nil, nil, false], calls[0]
      assert_equal [(:c1), (300 + 1 * 576) * 4, 250 * 4, 4096, 2 * 2304, nil, nil, false], calls[1]

      calls.clear
      kv = Array.new(2) { "\0" * (2 * 2304) }
      g.transfer_kv(3, kv, 3, from: 1)
      assert_equal [(:c0), (100 + 576) * 4, 800, 4096, 4608, kv[0], nil, true], calls[0]
      assert_equal [(:c1), (300 + 576) * 4, 1000, 4096, 4608, kv[1], nil, true], calls[1]

      calls.clear
      Tempfile.create('kv-session') do |file|
        g.transfer_kv(3, file, from: 1)
        assert_equal [(:c0), (100 + 576) * 4, 800, 4096, 4608, file.fileno, 0 * 3 * 2304 + 1 * 2304, false], calls[0]
        assert_equal [(:c1), (300 + 576) * 4, 1000, 4096, 4608, file.fileno, 1 * 3 * 2304 + 1 * 2304, false], calls[1]
      end
    end
  end
end

# US-01.1/CA-3 — validação automatizada de paridade F16 × Q8_0 (top-1/top-5 e
# relL2) via diagnostics/kv-parity.rb quando o modelo local está disponível.
class Inkling2KvParityToolTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def test_kv_parity_diagnostic_cli_documents_metrics
    path = File.join(Q::ROOT, 'diagnostics/kv-parity.rb')
    assert File.file?(path), "diagnostics/kv-parity.rb ausente em #{path}"
    out = IO.popen([RbConfig.ruby, path, '--help'], err: %i[child out], &:read)
    assert_includes out, 'f16'
    assert_includes out, 'q8_0'
    assert_includes out, 'relL2'
    assert_includes out, 'top-5'
    assert_includes out, 'reference-logits'
  end
end

# US-01.2/CA-1 — formulação da rotação Hadamard 128 nas camadas globais.
class Inkling2HadamardTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def hadamard
    assert Q::KVLayout.const_defined?(:HADAMARD), 'KVLayout::HADAMARD (formulação da rotação) ausente'
    Q::KVLayout::HADAMARD
  end

  def test_normalized_hadamard_128_is_orthogonal_and_preserves_dot_and_norm
    h = hadamard
    assert_equal 128, h::SIZE
    assert_equal [5, 11, 17, 23], h::GLOBAL_LAYERS
    assert_in_delta 1.0 / Math.sqrt(128), h::INV_SQRT_128, 1e-12
    a = Array.new(128) { |i| Math.sin(i * 0.37) }
    b = Array.new(128) { |i| Math.cos(i * 0.73) }
    ha = h.transform(a)
    hb = h.transform(b)
    assert_equal 128, ha.size
    # H^2 = I (a transformação normalizada é ortogonal e involutiva).
    back = h.transform(ha)
    worst = a.each_index.map { |i| (a[i] - back[i]).abs }.max
    assert_operator worst, :<, 1e-9
    # Preserva produto interno e norma.
    dot_ab = a.zip(b).sum { |x, y| x * y }
    dot_h = ha.zip(hb).sum { |x, y| x * y }
    assert_in_delta dot_ab, dot_h, 1e-9
    assert_in_delta a.sum { |x| x * x }, ha.sum { |x| x * x }, 1e-9
    assert_raises(ArgumentError) { h.transform(a[0, 127]) }
  end
end

# US-01.2/CA-1/CA-2 — seleção de variante Hadamard no Graph e kernel de rotação.
class Inkling2KvGraphTest
  def test_graph_selects_hadamard_and_q8_shader_variants
    g = Q::Graph::Group.allocate
    {
      ['q8_0', true] => ['attn_prep_q8_had', 'attn_split_q8'],
      ['q8_0', false] => ['attn_prep_q8', 'attn_split_q8'],
      ['f16', true] => ['attn_prep_had', 'attn_split'],
      ['f16', false] => ['attn_prep', 'attn_split']
    }.each do |(type, had), (prep, split)|
      g.instance_variable_set(:@kv_type, type)
      g.instance_variable_set(:@hadamard, had)
      assert_equal prep, g.send(:attn_prep_shader), "attn_prep #{type} had=#{had}"
      assert_equal split, g.send(:attn_split_shader), "attn_split #{type} had=#{had}"
    end
  end
end

class Inkling2KvQ8KernelTest
  def test_hadamard_rotates_q_and_k_only_on_global_and_keeps_swa_unrotated
    rng = Random.new(13)
    qraw = Array.new(N_HEAD * HEAD_DIM) { rng.rand(-0.5..0.5) }
    kconv = Array.new(N_HEAD_KV * HEAD_DIM) { rng.rand(-0.5..0.5) }
    vconv = Array.new(N_HEAD_KV * HEAD_DIM) { rng.rand(-0.5..0.5) }
    rraw = Array.new(N_HEAD * N_REL) { rng.rand(-0.5..0.5) }
    vnorm = vconv.each_slice(HEAD_DIM).flat_map do |head|
      inv = 1.0 / Math.sqrt(head.sum { |x| x * x } / HEAD_DIM + 1.0e-6)
      head.map { |x| x * inv }
    end
    had = Q::KVLayout::HADAMARD
    rot_q = qraw.each_slice(HEAD_DIM).flat_map { |h| had.transform(h) }
    rot_k = kconv.each_slice(HEAD_DIM).flat_map { |h| had.transform(h) }

    [[1, 3], [0, 3]].each do |tau_mode, pos_value|
      words = 0
      qraw_off = words; words += qraw.size
      qclip_off = words; words += qraw.size
      kconv_off = words; words += kconv.size
      kclip_off = words; words += kconv.size
      vconv_off = words; words += vconv.size
      vnorm_off = words; words += vnorm.size
      rraw_off = words; words += rraw.size
      rclip_off = words; words += rraw.size
      pos_off = words; words += 1
      tau_off = tau_mode == 1 ? words : 0
      words += 1 if tau_mode == 1
      kv_base = words; words += 4 * L::Q8_0_KV_WORDS
      fill = lambda do |buf|
        buf[qraw_off * 4, qraw.pack('e*').bytesize] = qraw.pack('e*')
        buf[kconv_off * 4, kconv.pack('e*').bytesize] = kconv.pack('e*')
        buf[vconv_off * 4, vconv.pack('e*').bytesize] = vconv.pack('e*')
        buf[rraw_off * 4, rraw.pack('e*').bytesize] = rraw.pack('e*')
        buf[pos_off * 4, 4] = [pos_value].pack('L<')
        buf[tau_off * 4, 4] = [1.0].pack('e') if tau_mode == 1
      end
      params = [qraw_off, qclip_off, 0, kconv_off, kclip_off, vconv_off, vnorm_off,
                rraw_off, rclip_off, 0, kv_base, pos_off, [22.6274166].pack('e').unpack1('L<'),
                [8.0].pack('e').unpack1('L<'), tau_off, [1.0e-6].pack('e').unpack1('L<')]
      arena = run_kernel('attn_prep_q8_had', words, params, 64,
                         output_offset: 0, output_bytes: words * 4, fill: fill)
      qclip = arena.byteslice(qclip_off * 4, qraw.size * 4).unpack('e*')
      kclip = arena.byteslice(kclip_off * 4, kconv.size * 4).unpack('e*')
      kv = arena.byteslice((kv_base + pos_value * L::Q8_0_KV_WORDS) * 4, L::Q8_0_KV_BYTES)
      if tau_mode == 1
        # Global: qclip e K rotacionados por Hadamard normalizada; V intacto.
        worst_q = qraw.each_index.map { |i| (rot_q[i] - qclip[i]).abs }.max
        assert_operator worst_q, :<, 1e-4, 'global qclip deve ser H(q*tau)'
        worst_kclip = kconv.each_index.map { |i| (rot_k[i] - kclip[i]).abs }.max
        assert_operator worst_kclip, :<, 1e-4, 'global kclip deve ser H(k)'
        assert_q8_matches(rot_k, kv.byteslice(0, L::Q8_0_K_WORDS * 4), 'global K rotacionado')
        assert_q8_matches(vnorm, kv.byteslice(L::Q8_0_K_WORDS * 4, L::Q8_0_V_WORDS * 4), 'global V')
      else
        # SWA: sem rotação (tau_off == 0).
        worst_q = qraw.each_index.map { |i| (qraw[i] - qclip[i]).abs }.max
        assert_operator worst_q, :<, 1e-5, 'SWA qclip não deve ser rotacionado'
        assert_q8_matches(kconv, kv.byteslice(0, L::Q8_0_K_WORDS * 4), 'SWA K não rotacionado')
        assert_q8_matches(vnorm, kv.byteslice(L::Q8_0_K_WORDS * 4, L::Q8_0_V_WORDS * 4), 'SWA V')
      end
    end
  end
end

# US-01.2/CA-2 — ferramenta de medição de custo decode/prefill por tipo de KV
# e Hadamard (registrada em evidencias/EP-01/T-01.2.3-green.log).
class Inkling2KvBenchToolTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def test_kv_bench_cli_documents_cost_metrics
    path = File.join(Q::ROOT, 'diagnostics/kv-bench.rb')
    assert File.file?(path), "diagnostics/kv-bench.rb ausente em #{path}"
    out = IO.popen([RbConfig.ruby, path, '--help'], err: %i[child out], &:read)
    assert_includes out, 'decode'
    assert_includes out, 'prefill'
    assert_includes out, 'ms/token'
    assert_includes out, 'f16'
    assert_includes out, 'q8_0'
    assert_includes out, 'hadamard'
  end
end
