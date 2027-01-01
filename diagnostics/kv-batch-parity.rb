#!/usr/bin/env ruby
# Paridade decode × prefill em lote por tipo de KV no Inkling2.
# Uso: [M=MODEL.gguf] [PROMPT=texto] [BATCH=4] ruby -Ilib diagnostics/kv-batch-parity.rb
USAGE = <<~TEXT
  Uso: [M=MODEL.gguf] ruby -Ilib diagnostics/kv-batch-parity.rb

  Compara, para f16 e q8_0, os logits do último token do prompt obtidos por
  decode token a token e por prefill em lote (BATCH, default 4); relata
  top-1, top-5 overlap e relL2 e a paridade q8_0 × f16 no lote.
TEXT
if ARGV.include?('--help') || ARGV.include?('-h')
  puts USAGE
  exit 0
end
require_relative '../lib/citri/engine/inkling2/engine'
Q = Citri::Engine::Inkling2::RX7900XTX
path = ENV['CITRI_INKLING2_MODEL'] || ENV['M'] || ARGV[0]
abort USAGE unless path && File.file?(path)
text = ENV['PROMPT'] || 'The quick brown fox jumps over the lazy dog.'
batch = Integer(ENV['BATCH'] || 4)
model = Q::Model.new(path)
vocab = Q::Vocab.open(path)
ids = Q::Vocab.tokens(vocab, text, true, false)
vocab_size = model.vocab_size_unpadded
warn "kv-batch-parity: tokens=#{ids.size} batch=#{batch} vocab=#{vocab_size}"

def top_k(values, k) = (0...values.size).max_by(k) { |i| values[i] }
def rel_l2(a, b)
  num = a.each_index.sum { |i| (a[i] - b[i])**2 }
  den = a.sum { |v| v * v }
  Math.sqrt(num / den)
end
def vals(bytes) = bytes.unpack('e*')

last = {}
[['f16', false], ['q8_0', true]].each do |type, had|
  capacity = [ids.size + batch + 16, 32].max
  g = Q::Graph.new(model, capacity: capacity, kv_type: type, hadamard: had)
  dec = nil
  ids.each_with_index { |id, pos| dec = g.decode_token(id, pos) }
  g.close
  GC.start
  g = Q::Graph.new(model, capacity: capacity, batch: batch, kv_type: type, hadamard: had)
  g.prefill(ids[0...-1], 0)
  bat = g.decode_token(ids.last, ids.size - 1)
  g.close
  GC.start
  d = vals(dec)
  b = vals(bat)
  td = top_k(d, 5)
  tb = top_k(b, 5)
  rel = rel_l2(d, b)
  overlap = (td & tb).size
  puts format('type=%s decode vs batch: top1 %d/%d %s top5-overlap %d/5 relL2 %.4g',
              type, td.first, tb.first, td.first == tb.first ? 'MATCH' : 'MISMATCH', overlap, rel)
  last[type] = b
  raise "decode x batch mismatch for #{type}" unless td.first == tb.first && overlap >= 4
end
f = last['f16']
q = last['q8_0']
tf = top_k(f, 5)
tq = top_k(q, 5)
overlap = (tf & tq).size
puts format('q8_0 batch vs f16 decode: top1 %d/%d %s top5-overlap %d/5 relL2 %.4g',
            tf.first, tq.first, tf.first == tq.first ? 'MATCH' : 'MISMATCH', overlap, rel_l2(f, q))
raise 'q8_0 x f16 batch mismatch' unless tf.first == tq.first && overlap >= 4
Q::Vocab.close(vocab)
puts 'kv-batch-parity: OK'
