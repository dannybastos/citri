#!/usr/bin/env ruby
# Vision validation helper for Inkling2 (EP-03).
#
#   RUBYLIB=lib CITRI_INKLING2_MODEL=<target.gguf> \
#     CITRI_INKLING2_MMPROJ=<mmproj-Inkling-2-Mini-BF16.gguf> \
#     ruby diagnostics/vision-check.rb --encode | --generate | --api
#       --encode   opens the vocab and the mtmd projector (CPU), tokenizes and
#                  encodes a small synthetic PNG and checks the embedding rows;
#       --generate runs a chat generation with that image through the engine;
#       --api      exercises the OpenAI HTTP endpoints with and without --mmproj.
#   Without the model/mmproj it reports `pending` and exits 2 (never fabricates
#   results).
#
# Options: --context N (default 4096), --limit N (generated tokens, default 4).

root = File.expand_path('..', __dir__)
$LOAD_PATH.unshift(File.join(root, 'lib'))
require 'zlib'
require 'base64'
require 'json'
require 'citri/engine/inkling2/engine'

Q = Citri::Engine::Inkling2::RX7900XTX
mode = if ARGV.include?('--generate')
         :generate
       elsif ARGV.include?('--api')
         :api
       else
         :encode
       end

def opt_arg(name, default = nil)
  return default unless ARGV.include?(name)
  ARGV[ARGV.index(name) + 1] || raise(ArgumentError, "#{name} needs a value")
end

def clock
  Process.clock_gettime(Process::CLOCK_MONOTONIC)
end

def png(width = 40, height = 40, rgb = [255, 0, 0])
  raw = (0...height).map { "\0".b + (0...width).map { rgb.pack('C3') }.join }.join
  chunk = lambda do |type, data|
    [data.bytesize].pack('N') + type + data + [Zlib.crc32(type + data)].pack('N')
  end
  "\x89PNG\r\n\x1a\n".b +
    chunk.call('IHDR', [width, height, 8, 2, 0, 0, 0].pack('NNCCCCC')) +
    chunk.call('IDAT', Zlib::Deflate.deflate(raw)) +
    chunk.call('IEND', ''.b)
end

def data_url(bytes, mime = 'image/png')
  "data:#{mime};base64,#{[bytes].pack('m0')}"
end

def require_real_models!
  target = ENV['CITRI_INKLING2_MODEL'].to_s
  mmproj = ENV['CITRI_INKLING2_MMPROJ'].to_s
  missing = []
  missing << 'CITRI_INKLING2_MODEL' if target.empty? || !File.file?(target)
  missing << 'CITRI_INKLING2_MMPROJ' if mmproj.empty? || !File.file?(mmproj)
  return [nil, nil, missing] unless missing.empty?
  [target, mmproj, []]
end

target_path, mmproj_path, missing = require_real_models!
unless missing.empty?
  warn "pending: Inkling2 vision validation requires #{missing.join(' and ')} " \
       "(the Inkling-2-Mini target GGUF and mmproj-Inkling-2-Mini-BF16.gguf); no result invented"
  exit 2
end

def encode_check(model_path, mmproj_path)
  vocab = Q::Vocab.open(model_path)
  images = Q::Images.new(mmproj_path, vocab, 2304)
  bytes = png(40, 40)
  index, ids = images.ids(bytes)
  images.with({index => bytes}) do
    encoded = images.encode(ids)
    finite = ids.all? { |id| images.row(id).unpack('e*').all?(&:finite?) }
    row_bytes = images.row(ids.first).bytesize
    width = row_bytes / 4
    ok = finite && encoded == 1 && ids.size == 1 && width == 2304
    puts format('vision encode: %s tokens=%d width=%d finite=%s index=%d encoded_images=%d',
                ok ? 'ok' : 'FAIL', ids.size, width, finite, index, encoded)
    ok ? 0 : 1
  end
ensure
  images&.close
  Q::Vocab.close(vocab) if vocab
end

def generate_check(model_path, mmproj_path, context:, limit:)
  engine = Q.new(model: model_path, mmproj: mmproj_path, context_size: context, temperature: 0.0, reasoning: 'none')
  bytes = png(40, 40)
  messages = [{'role' => 'user', 'content' => [
    {'type' => 'text', 'text' => 'What color is this image? Answer in one word.'},
    {'type' => 'image_url', 'image_url' => {'url' => data_url(bytes)}}
  ]}]
  request = Citri::OpenAI::Request.new(chat: true, data: {'messages' => messages}, sampling: {temperature: 0.0},
                                       seed: 1, stops: [], reuse: false, cache_key: nil)
  t0 = clock
  prepared = engine.prepare(request)
  image_tokens = prepared.ids.count(&:negative?)
  if image_tokens.positive?
    timings = Citri::OpenAI::Timings.new
    content = +''
    reasoning = +''
    reason, cached = engine.complete(prepared, request, limit, timings) do |field, value|
      case field
      when :content then content << value
      when :reasoning_content then reasoning << value
      end
    end
    elapsed = (clock - t0) * 1000.0
    puts format('vision generate: ok prompt_tokens=%d image_tokens=%d generated=%d reason=%s cached=%d elapsed_ms=%.1f content=%p reasoning=%p',
                prepared.prompt_tokens, image_tokens, timings.predicted_n, reason, cached, elapsed, content, reasoning)
    0
  else
    puts 'vision generate: FAIL no image tokens in the prompt'
    1
  end
ensure
  engine&.close
end

def api_check(model_path, mmproj_path, context:, limit:)
  require 'rack/mock_request'
  require 'stringio'
  post = lambda do |engine, data|
    env = Rack::MockRequest.env_for('/v1/chat/completions', method: 'POST', input: JSON.generate(data),
                                    'CONTENT_TYPE' => 'application/json')
    status, _headers, body = engine.call(env)
    text = if body.respond_to?(:call)
             io = StringIO.new
             body.call(io)
             io.string
           else
             body.join
           end
    [status, JSON.parse(text)]
  end
  bytes = png(40, 40)
  messages = [{'role' => 'user', 'content' => [
    {'type' => 'text', 'text' => 'What color is this image? Answer in one word.'},
    {'type' => 'image_url', 'image_url' => {'url' => data_url(bytes)}}
  ]}]
  ok = true
  engine = Q.new(model: model_path, mmproj: mmproj_path, context_size: context, temperature: 0.0, reasoning: 'none')
  begin
    status, body = post.call(engine, {'messages' => messages, 'max_tokens' => limit, 'temperature' => 0.0})
    usage = body['usage'] || {}
    content = body.dig('choices', 0, 'message', 'content').to_s
    reasoning = body.dig('choices', 0, 'message', 'reasoning_content').to_s
    good = status == 200 && usage['prompt_tokens'].to_i.positive? && usage['completion_tokens'].to_i.positive?
    puts format('api image: %s status=%d prompt_tokens=%s completion_tokens=%s content=%p reasoning=%p',
                good ? 'ok' : 'FAIL', status, usage['prompt_tokens'], usage['completion_tokens'], content, reasoning)
    ok &&= good
  ensure
    engine.close
  end
  plain = Q.new(model: model_path, context_size: context, temperature: 0.0, reasoning: 'none')
  begin
    status, body = post.call(plain, {'messages' => messages, 'max_tokens' => 1, 'temperature' => 0.0})
    message = body.dig('error', 'message').to_s
    good = status == 400 && message.include?('--mmproj')
    puts format('api rejection: %s status=%d message=%p', good ? 'ok' : 'FAIL', status, message)
    ok &&= good
  ensure
    plain.close
  end
  ok ? 0 : 1
end

context = (ENV['CITRI_VISION_CONTEXT'] || opt_arg('--context', 4096)).to_i
limit = (ENV['CITRI_VISION_LIMIT'] || opt_arg('--limit', 4)).to_i
code = case mode
       when :encode then encode_check(target_path, mmproj_path)
       when :generate then generate_check(target_path, mmproj_path, context: context, limit: limit)
       when :api then api_check(target_path, mmproj_path, context: context, limit: limit)
       end
exit code
