#!/usr/bin/env ruby
# Mede o custo de decode e prefill do Inkling2 por tipo de KV (f16/q8_0) e
# rotação Hadamard nas camadas globais.
#
# Uso:
#   M=/caminho/Inkling-2-Mini.gguf ruby -Ilib diagnostics/kv-bench.rb
#   ruby -Ilib diagnostics/kv-bench.rb --help
#
# Relata ms/token de decode e de prefill em lote para: f16 (sem Hadamard),
# q8_0 sem Hadamard e q8_0 com Hadamard (default); com HADAMARD_F16=1 inclui
# também f16 com Hadamard. Variáveis: M/CITRI_INKLING2_MODEL, DECODE_TOKENS
# (default 32), PREFILL_TOKENS (default 128), PREFILL_BATCH (default 128).
USAGE = <<~TEXT
  Uso: [M=MODEL.gguf] ruby -Ilib diagnostics/kv-bench.rb
       ruby -Ilib diagnostics/kv-bench.rb --help

  Mede ms/token de decode e prefill (lote) para os casos f16, q8_0 sem
  hadamard e q8_0 com hadamard (HADAMARD_F16=1 acrescenta f16 com hadamard).
  Variáveis: M/CITRI_INKLING2_MODEL, DECODE_TOKENS, PREFILL_TOKENS,
  PREFILL_BATCH.
TEXT
if ARGV.include?('--help') || ARGV.include?('-h')
  puts USAGE
  exit 0
end

require_relative '../lib/citri/engine/inkling2/engine'
Q = Citri::Engine::Inkling2::RX7900XTX

path = ENV['CITRI_INKLING2_MODEL'] || ENV['M'] || ARGV[0]
abort USAGE unless path && File.file?(path)
decode_n = Integer(ENV['DECODE_TOKENS'] || 32)
prefill_n = Integer(ENV['PREFILL_TOKENS'] || 128)
batch = Integer(ENV['PREFILL_BATCH'] || 128)

model = Q::Model.new(path)
vocab = Q::Vocab.open(path)
base_ids = Q::Vocab.tokens(vocab, ENV['PROMPT'] || 'The quick brown fox jumps over the lazy dog. ', true, false)
warn "kv-bench: #{File.basename(path)} decode=#{decode_n} prefill=#{prefill_n} batch=#{batch}"
cases = [['f16', false], ['q8_0', false], ['q8_0', true]]
cases << ['f16', true] if ENV['HADAMARD_F16'] == '1'
capacity = 2 + decode_n + prefill_n + 16

cases.each do |type, had|
  graph = Q::Graph.new(model, capacity: capacity, batch: batch, kv_type: type, hadamard: had)
  # Aquecimento: compila pipelines/primeiro uso dos buffers.
  graph.decode_token(base_ids[0], 0)
  graph.decode_token(base_ids[1], 1)
  pos = 2
  t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  decode_n.times do |i|
    graph.decode_token(base_ids[i % base_ids.size], pos)
    pos += 1
  end
  t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  ids = Array.new(prefill_n) { |i| base_ids[i % base_ids.size] }
  graph.prefill(ids, pos)
  t2 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  graph.close
  GC.start
  decode_ms = (t1 - t0) * 1000.0 / decode_n
  prefill_ms = (t2 - t1) * 1000.0 / prefill_n
  puts format('kv_type=%-5s hadamard=%-3s decode=%.3f ms/token prefill=%.3f ms/token',
              type, had ? 'on' : 'off', decode_ms, prefill_ms)
end
Q::Vocab.close(vocab)
