#!/usr/bin/env ruby
# Validação de paridade do KV do Inkling2: F16 × Q8_0 (e, quando disponível,
# contra build/reference-logits com cp.type_k/v=Q8_0).
#
# Uso:
#   M=/caminho/Inkling-2-Mini.gguf REFERENCE_LOGITS=build/inkling2-ref/logits.bin \
#     ruby -Ilib diagnostics/kv-parity.rb
#   ruby -Ilib diagnostics/kv-parity.rb --help
#
# Variáveis: M ou CITRI_INKLING2_MODEL (GGUF), PROMPT (texto, default
# "The capital of France is"), KV_TYPES (lista separada por vírgula, default
# "f16,q8_0"), REFERENCE_LOGITS (opcional; saída do reference-logits com
# cp.type_k/v=Q8_0 para os mesmos tokens). Saída por token: top-1, top-5
# (overlap), relL2 entre os tipos e contra a referência.
USAGE = <<~TEXT
  Uso: [M=MODEL.gguf] [REFERENCE_LOGITS=ref.f32] ruby -Ilib diagnostics/kv-parity.rb
       ruby -Ilib diagnostics/kv-parity.rb --help

  Compara os logits do Inkling2 para os tipos de KV f16 e q8_0 (--kv-type),
  no mesmo modelo/prompt, e opcionalmente contra reference-logits
  (cp.type_k/v=Q8_0). Relata top-1, top-5 overlap e relL2 por token.
  Variáveis: M/CITRI_INKLING2_MODEL, PROMPT, KV_TYPES, REFERENCE_LOGITS.
TEXT
if ARGV.include?('--help') || ARGV.include?('-h')
  puts USAGE
  exit 0
end

require_relative '../lib/citri/engine/inkling2/engine'
Q = Citri::Engine::Inkling2::RX7900XTX

path = ENV['CITRI_INKLING2_MODEL'] || ENV['M'] || ARGV[0]
abort USAGE unless path && File.file?(path)
text = ENV['PROMPT'] || 'The capital of France is'
types = (ENV['KV_TYPES'] || 'f16,q8_0').split(',').map(&:strip)
abort 'KV_TYPES vazio' if types.empty?

model = Q::Model.new(path)
vocab = Q::Vocab.open(path)
ids = Q::Vocab.tokens(vocab, text, true, false)
vocab_size = model.vocab_size_unpadded
warn "kv-parity: #{File.basename(path)} prompt=#{text.inspect} tokens=#{ids.inspect} vocab=#{vocab_size}"

logits = {}
types.each do |type|
  t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  graph = Q::Graph.new(model, capacity: [ids.size + 4, 16].max, kv_type: type)
  bytes = +''.b
  ids.each_with_index do |id, pos|
    bytes << graph.decode_token(id, pos)
  end
  graph.close
  dt = Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0
  abort "tamanho inesperado de logits para #{type}: #{bytes.bytesize}" unless bytes.bytesize == ids.size * vocab_size * 4
  logits[type] = bytes
  GC.start
  warn format('kv-parity: type=%s %d tokens em %.2fs', type, ids.size, dt)
end

ref = nil
if (ref_path = ENV['REFERENCE_LOGITS'])
  data = File.binread(ref_path)
  abort "reference-logits #{ref_path}: #{data.bytesize} B != #{ids.size * vocab_size * 4} B" unless data.bytesize == ids.size * vocab_size * 4
  ref = data
end

def top_k(values, k)
  (0...values.size).max_by(k) { |i| values[i] }
end

def rel_l2(a, b)
  num = 0.0
  den = 0.0
  a.each_index do |i|
    num += (a[i] - b[i])**2
    den += a[i] * a[i]
  end
  Math.sqrt(num / den)
end

by_pos = types.to_h { |t| [t, logits[t]] }
all_match = true
ids.size.times do |pos|
  vals = types.to_h { |t| [t, logits[t].byteslice(pos * vocab_size * 4, vocab_size * 4).unpack('e*')] }
  tops = vals.transform_values { |v| top_k(v, 5) }
  line = ["token #{pos}"]
  base_type = types.first
  types.drop(1).each do |type|
    a, b = vals[base_type], vals[type]
    overlap = (tops[base_type] & tops[type]).size
    match = tops[base_type].first == tops[type].first
    all_match &&= match && overlap >= 4
    line << format('%s vs %s: top1 %d/%d %s top5-overlap %d/5 relL2 %.4g',
                   base_type, type, tops[base_type].first, tops[type].first, match ? 'MATCH' : 'MISMATCH',
                   overlap, rel_l2(a, b))
  end
  if ref
    r = ref.byteslice(pos * vocab_size * 4, vocab_size * 4).unpack('e*')
    rtop = top_k(r, 5)
    types.each do |type|
      v = vals[type]
      t5 = tops[type]
      match = rtop.first == t5.first
      overlap = (rtop & t5).size
      all_match &&= match && overlap >= 4
      line << format('%s vs ref(Q8_0): top1 %d/%d %s top5-overlap %d/5 relL2 %.4g',
                     type, rtop.first, t5.first, match ? 'MATCH' : 'MISMATCH', overlap, rel_l2(r, v))
    end
  end
  puts line.join(' | ')
end
unless all_match || ENV['ALLOW_TOP1_DIVERGENCE'] == '1'
  warn 'kv-parity: FALHA de paridade (top-1 divergente ou top-5 overlap < 4/5)'
  exit 1
end
Q::Vocab.close(vocab)
puts 'kv-parity: OK'
