#!/usr/bin/env ruby
# DSpark draft validation/benchmark helper (EP-02).
#
#   ruby diagnostics/dspark-check.rb --synthetic
#       GPU sanity with a tiny synthetic DSpark GGUF (no real model needed):
#       context injection, anchor-first greedy proposal and determinism.
#   RUBYLIB=lib CITRI_INKLING2_MODEL=<target.gguf> \
#     CITRI_DSPARK_MODEL=<dspark-Inkling-2-Mini-Q8_0.gguf> \
#     ruby diagnostics/dspark-check.rb --validate | --benchmark
#       Real model load/validation, greedy parity with and without the draft
#       at widths 2/4/8 and draft timing; without the models it reports
#       `pending` and exits 2 (never fabricates results).
#
# Options: --width N (2/4/8, default 4; validation defaults to 2,4,8),
#          --limit N (generated tokens; default 32 validate, 64 benchmark),
#          --context N (default 256), --kv-type f16|q8_0, --raw (validation
#          uses the raw text prompt instead of the chat template).

root = File.expand_path('..', __dir__)
$LOAD_PATH.unshift(File.join(root, 'lib'))
require 'citri/engine/inkling2/engine'
require_relative '../test/inkling2_dspark_fixture'

Q = Citri::Engine::Inkling2::RX7900XTX
mode = if ARGV.include?('--synthetic')
         :synthetic
       elsif ARGV.include?('--benchmark')
         :benchmark
       else
         :validate
       end

def opt_arg(name, default = nil)
  return default unless ARGV.include?(name)
  ARGV[ARGV.index(name) + 1] || raise(ArgumentError, "#{name} needs a value")
end

def clock
  Process.clock_gettime(Process::CLOCK_MONOTONIC)
end

def run_synthetic(width: 4)
  require 'tempfile'
  DSparkFixture.with_gpu_model do |model, _path|
    g = Q::DSparkGraph.new(model, max_width: width)
    begin
      rng = Random.new(12_345)
      rows = 3
      unit = model.target_layers.size * model.embedding_length * 4
      features = Array.new(rows * model.target_layers.size * model.embedding_length) { rng.rand(-0.25..0.25) }.pack('e*')
      raise "feature payload #{features.bytesize} != #{rows * unit}" unless features.bytesize == rows * unit
      t0 = clock
      g.inject(features, 0, rows)
      t_inject = (clock - t0) * 1000.0
      t0 = clock
      p1 = g.propose(pos: rows, anchor: 5, width: width, temperature: 0.0)
      t_propose = (clock - t0) * 1000.0
      p2 = g.propose(pos: rows, anchor: 5, width: width, temperature: 0.0)
      deterministic = p1.map { |h| h[:id] } == p2.map { |h| h[:id] }
      valid_ids = p1.all? { |h| h[:id].is_a?(Integer) && h[:id].between?(0, model.vocab_size - 1) }
      token_count = width - (model.sample_from_anchor? ? 0 : 1)
      if deterministic && valid_ids && p1.size == token_count
        puts format('synthetic: ok width=%d rows=%d inject=%.2fms propose=%.2fms deterministic=true tokens=%s',
                    width, rows, t_inject, t_propose, p1.map { |h| h[:id] }.join(','))
        0
      else
        puts format('synthetic: FAIL width=%d proposals=%d deterministic=%s valid=%s',
                    width, p1.size, deterministic, valid_ids)
        1
      end
    ensure
      g.close
    end
  end
end

def require_real_models!
  dspark = ENV['CITRI_DSPARK_MODEL'].to_s
  target = ENV['CITRI_INKLING2_MODEL'].to_s
  missing = []
  missing << 'CITRI_DSPARK_MODEL' if dspark.empty? || !File.file?(dspark)
  missing << 'CITRI_INKLING2_MODEL' if target.empty? || !File.file?(target)
  return [nil, nil, missing] unless missing.empty?
  [target, dspark, []]
end

if mode == :synthetic
  width = (opt_arg('--width', 4)).to_i
  exit run_synthetic(width: width)
end

target_path, dspark_path, missing = require_real_models!
unless missing.empty?
  warn "pending: real DSpark validation/benchmark requires #{missing.join(' and ')} " \
       "(dspark-Inkling-2-Mini-Q8_0.gguf and the Inkling-2-Mini target GGUF); no result invented"
  exit 2
end

CONTEXT = (ENV['CITRI_DSPARK_CONTEXT'] || opt_arg('--context', 256)).to_i
KV_TYPE = ENV['CITRI_DSPARK_KV'] || opt_arg('--kv-type', 'f16')
CHAT_PROMPT = ENV['CITRI_DSPARK_PROMPT'] || 'The capital of France is'
RAW_PROMPT = ENV['CITRI_DSPARK_RAW_PROMPT'] || 'The capital of France is'

def build_engine(target_path, draft_path, width:, context:, kv_type:)
  options = {model: target_path, context_size: context, kv_type: kv_type,
             temperature: 0.0, reasoning: 'low'}
  if draft_path
    options[:draft] = draft_path
    options[:draft_width] = width
    options[:draft_p_min] = 0.0
  end
  Q.new(**options)
end

# Runs one greedy generation in the engine's prompt cache and returns the
# emitted token ids and the real timings (including draft counters).
def generate(engine, prompt, limit:, chat: true)
  data = if chat
           {'messages' => [{'role' => 'user', 'content' => prompt}], 'temperature' => 0.0}
         else
           {'prompt' => prompt, 'temperature' => 0.0}
         end
  request = Citri::OpenAI::Request.new(chat: chat, data: data, sampling: {}, seed: 1,
                                       stops: [], reuse: false, cache_key: nil)
  prepared = engine.prepare(request)
  timings = Citri::OpenAI::Timings.new
  ids = []
  engine.prompt_cache.generate(prepared.ids, limit, sampling: prepared.sampling, seed: 1,
                               reuse: false, timings: timings) { |id| ids << id }
  {ids: ids, prompt_n: prepared.ids.size, stats: timings.to_h}
end

def generate_baseline(target_path, prompt, limit:, chat:)
  engine = build_engine(target_path, nil, width: nil, context: CONTEXT, kv_type: KV_TYPE)
  generate(engine, prompt, limit: limit, chat: chat)
ensure
  engine&.close
end

def generate_with_draft(target_path, dspark_path, prompt, limit:, width:, chat:)
  engine = build_engine(target_path, dspark_path, width: width, context: CONTEXT, kv_type: KV_TYPE)
  generate(engine, prompt, limit: limit, chat: chat)
ensure
  engine&.close
end

def parity_line(label, width, base, draft)
  stats = draft[:stats]
  rate = stats[:draft_acceptance_rate]
  format('%s width=%d chattemplate=%s tokens=%d parity=%s base_tok_s=%.2f draft_tok_s=%.2f ' \
         'drafts=%d accepted=%d rate=%s',
         label, width, label.include?('chat'), draft[:ids].size, draft[:ids] == base[:ids],
         base[:stats][:predicted_per_second].to_f, stats[:predicted_per_second].to_f,
         stats[:draft_n].to_i, stats[:draft_n_accepted].to_i,
         rate.nil? ? 'n/a' : format('%.3f', rate))
end

if mode == :validate
  target_model = Q::Model.new(target_path)
  draft_model = Q::DSparkModel.new(dspark_path, target: target_model)
  draft_model.validate_target!(target_model)
  layout = Q::DSparkLayout.new(draft_model, target: target_model, width: opt_arg('--width', 4).to_i,
                               context_size: CONTEXT)
  puts format('load: model=%s draft=%s arch=%s block=%d target_layers=%s markov_context=%s confidence=%s ' \
              'shared_output=%s context_ring=%d block_size=%d',
              File.basename(target_path), File.basename(dspark_path), draft_model.architecture,
              draft_model.block_count, draft_model.target_layers.inspect,
              draft_model.has_markov_context?, draft_model.has_confidence_head?,
              draft_model.shared_output?, layout.context_size, draft_model.block_size)
  limit = (ENV['CITRI_DSPARK_LIMIT'] || opt_arg('--limit', 32)).to_i
  widths = if ENV['CITRI_DSPARK_WIDTHS']
             ENV['CITRI_DSPARK_WIDTHS'].split(',').map { |w| Integer(w.strip) }
           elsif opt_arg('--width', nil)
             [Integer(opt_arg('--width', 4))]
           else
             [2, 4, 8]
           end
  prompts = [['chat', CHAT_PROMPT, true]]
  prompts << ['raw', RAW_PROMPT, false] unless ARGV.include?('--raw')
  prompts = [['raw', RAW_PROMPT, false]] if ARGV.include?('--raw')
  failures = 0
  bases = {}
  prompts.each do |label, prompt, chat|
    bases[label] = generate_baseline(target_path, prompt, limit: limit, chat: chat)
    puts format('baseline: prompt=%s tokens=%d prompt_n=%d tok_s=%.2f',
                label, bases[label][:ids].size, bases[label][:prompt_n],
                bases[label][:stats][:predicted_per_second].to_f)
  end
  widths.each do |width|
    prompts.each do |label, prompt, chat|
      draft = generate_with_draft(target_path, dspark_path, prompt, limit: limit, width: width, chat: chat)
      ok = draft[:ids] == bases[label][:ids]
      failures += 1 unless ok
      puts parity_line("validate[#{label}]", width, bases[label], draft)
      puts "  base_ids=#{bases[label][:ids].inspect}" unless ok
      puts "  draft_ids=#{draft[:ids].inspect}" unless ok
    end
  end
  if failures.zero?
    puts 'validate: ok parity=true (greedy outputs identical with/without draft)'
    exit 0
  else
    puts "validate: FAIL parity_failures=#{failures}"
    exit 1
  end
end

# --benchmark: greedy generation with and without the draft, real timings.
width = (ENV['CITRI_DSPARK_WIDTH'] || opt_arg('--width', 4)).to_i
limit = (ENV['CITRI_DSPARK_LIMIT'] || opt_arg('--limit', 64)).to_i
prompt = ARGV.include?('--raw') ? [RAW_PROMPT, false] : [CHAT_PROMPT, true]
base = generate_baseline(target_path, prompt[0], limit: limit, chat: prompt[1])
draft = generate_with_draft(target_path, dspark_path, prompt[0], limit: limit, width: width, chat: prompt[1])
stats = draft[:stats]
rate = stats[:draft_acceptance_rate]
parity = draft[:ids] == base[:ids]
base_rate = base[:stats][:predicted_per_second].to_f
draft_rate = stats[:predicted_per_second].to_f
speedup = base_rate.positive? ? draft_rate / base_rate : 0.0
puts format('benchmark: model=%s draft=%s width=%d tokens=%d baseline_tok_s=%.2f draft_tok_s=%.2f ' \
            'speedup=%.3fx parity=%s drafts=%d accepted=%d rejected=%d rate=%s',
            File.basename(target_path), File.basename(dspark_path), width, draft[:ids].size,
            base_rate, draft_rate, speedup, parity, stats[:draft_n].to_i, stats[:draft_n_accepted].to_i,
            stats[:draft_n_rejected].to_i, rate.nil? ? 'n/a' : format('%.3f', rate))
exit(parity ? 0 : 1)
