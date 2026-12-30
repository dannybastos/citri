require_relative 'rx7900xtx/base'
require_relative 'rx7900xtx/gguf'
require_relative 'rx7900xtx/model'
require_relative 'rx7900xtx/template_json'
require_relative 'rx7900xtx/sampling'
require_relative 'rx7900xtx/chat'
require_relative 'rx7900xtx/models'
require_relative 'rx7900xtx/memory_budget'
require_relative 'rx7900xtx/graph'
require_relative 'rx7900xtx/native'
require 'citri/open_ai'
require 'citri/hf_cache'

class Citri::Engine::Inkling2::RX7900XTX
  include Citri::OpenAI

  def self.valid_options
    {
      '-m, --model SPEC' => "#{Models::PRESETS.keys.join(' or ')}, downloaded from the Hugging Face Hub, or a local GGUF (default #{Models::DEFAULT})",
      '--context-size N' => 'Context capacity in tokens (default: 262144 or the model\'s context length)',
      '--gpu INDEX' => 'Vulkan GPU index (default: an RX 7900 XTX, else another RDNA3 or RDNA4 Radeon)',
      '--model-id NAME' => 'Model ID reported by the API (default: the GGUF general.name)',
      '--max-output-tokens N' => 'Output token cap (default remaining context)',
      '--seed N' => 'Sampling seed (default random per request)',
      '--reasoning LEVEL' => "Inkling-2 effort: #{Sampling::EFFORTS.join(', ')}, or a number from 0.0 to 0.99 (default #{Sampling::DEFAULT_EFFORT})",
      '--temperature N' => 'Sampling temperature (default 1.0; 0 for greedy)',
      '--reasoning-temperature N' => 'Temperature during reasoning (defaults to --temperature)',
      '--top-p P' => 'Nucleus probability (default 1.0)',
      '--top-k K' => 'Candidate count (default 50)',
      '--min-p P' => 'Minimum probability relative to the most likely token (default 0)',
      '--presence-penalty N' => 'Presence penalty for recent tokens (default 0)',
      '--repetition-penalty N' => 'Repetition penalty for recent tokens (default 1)',
      '--cache-sessions N' => 'Cached sessions including the active one (default 4)',
      '--cache-storage MODE' => 'Prompt cache storage: file or ram (default ram)',
      '--cache-size MIB' => 'Prompt cache budget in MiB (default 4096)'
    }
  end

  attr_reader :model_id, :context_size, :default_seed, :max_output_tokens

  def initialize(model: Models::DEFAULT, context_size: nil, gpu: nil, model_id: nil, max_output_tokens: nil, seed: nil,
                 reasoning: Sampling::DEFAULT_EFFORT, temperature: nil, reasoning_temperature: nil,
                 top_p: nil, top_k: nil, min_p: nil, presence_penalty: nil, repetition_penalty: nil,
                 cache_sessions: 4, cache_storage: :ram, cache_size: 4096)
    requested_context = context_size.nil? ? nil : integer('context-size', context_size)
    raise ArgumentError, 'context-size must be positive' if requested_context && !requested_context.positive?
    gpu_index = gpu.nil? ? nil : integer('gpu', gpu)
    raise ArgumentError, 'GPU index must be nonnegative' if gpu_index&.negative?
    @gpu_index = gpu_index
    @max_output_tokens = integer('max-output-tokens', max_output_tokens) if max_output_tokens
    raise ArgumentError, 'max-output-tokens must be positive' if @max_output_tokens && !@max_output_tokens.positive?
    @default_seed = integer('seed', seed) if seed
    sessions = integer('cache-sessions', cache_sessions)
    raise ArgumentError, 'cache-sessions must be positive' unless sessions.positive?
    storage = cache_storage.to_sym
    raise ArgumentError, 'cache-storage must be file or ram' unless %i[file ram].include?(storage)
    budget = integer('cache-size', cache_size)
    raise ArgumentError, 'cache-size must be nonnegative' if budget.negative?
    @sampling_options = {temperature: temperature, reasoning_temperature: reasoning_temperature, top_p: top_p, min_p: min_p,
                         presence_penalty: presence_penalty, repetition_penalty: repetition_penalty}
                        .compact.transform_values { |v| Float(v) }
    @sampling_options[:top_k] = integer('top-k', top_k) if top_k
    @reasoning = parse_reasoning(reasoning)
    model_path = Models.resolve(model)
    @model = Model.new(model_path)
    @context_size = MemoryBudget.resolve(@model, requested_context, gpu_index: gpu_index)
    @defaults = Sampling.new(reasoning: @reasoning, defaults: @model.sampling_defaults, **@sampling_options)
    @model_id = model_id || @model.name || File.basename(model_path, '.gguf')
    @vocab = Vocab.open(model_path)
    @specials = Vocab.specials(@vocab)
    @special_ids = @specials.to_h { |id, text, _| [text, id] }
    @cache = nil
    @graph = nil
  end

  def properties
    {model_path: File.basename(@model.path),
     modalities: {vision: false, audio: false, video: false},
     chat_template: @model.chat_template,
     chat_template_caps: {reasoning_effort_levels: Sampling::EFFORTS},
     default_generation_settings: {n_ctx: @context_size, params: {reasoning_effort: @reasoning, seed: @default_seed || -1,
       n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
       top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
       presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}}}
  end

  Prepared = Struct.new(:ids, :sampling, :conversation, :images, keyword_init: true) do
    def prompt_tokens = ids.size
  end

  def prepare(request)
    data = request.data
    if request.chat
      kwargs = data.fetch('chat_template_kwargs', {})
      raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
      effort = @reasoning
      effort = data['reasoning_effort'] if data['reasoning_effort']
      effort = kwargs['reasoning_effort'] if kwargs.key?('reasoning_effort')
      sampling = Sampling.new(reasoning: effort, defaults: @model.sampling_defaults, **@sampling_options.merge(request.sampling))
      conversation = Chat.new(data['messages'], data.fetch('tools', []), choice: data.fetch('tool_choice', 'auto'))
      text = conversation.prompt(sampling)
      raise ArgumentError, 'images need a server started with --mmproj' if conversation.has_images?
      ids = Vocab.tokens(@vocab, text, true, false)
    else
      sampling = Sampling.new(reasoning: @reasoning, defaults: @model.sampling_defaults, **@sampling_options.merge(request.sampling))
      text = data['prompt']
      raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
      ids = Vocab.tokens(@vocab, text, true, false)
      conversation = nil
    end
    raise ArgumentError, "prompt has #{ids.size} tokens but the context holds #{@context_size}" if ids.size > @context_size
    Prepared.new(ids: ids, sampling: sampling, conversation: conversation, images: {})
  end

  def graph
    @graph ||= Graph.new(@model, capacity: @context_size, gpu_index: @gpu_index)
  end

  def complete(prepared, request, limit, timings)
    return ['length', 0] if limit && limit <= 0
    engine_graph = graph
    engine_graph.reset_state!
    ids = prepared.ids
    sampling = prepared.sampling
    conversation = prepared.conversation
    rng = Random.new(request.seed || @default_seed || Random.new_seed)
    history = sampling.penalties? ? ids.last(Sampling::HISTORY + 1)[0...-1] : nil
    timings.start_prompt(ids.size, 0)
    logits = nil
    pos = 0
    ids.each do |id|
      logits = engine_graph.decode_token(id, pos)
      pos += 1
    end
    timings.finish_prompt

    header_id = @special_ids['<|message_model|>']
    think_id = @special_ids['<|content_thinking|>']
    text_id = @special_ids['<|content_text|>']
    tool_id = @special_ids['<|content_invoke_tool_json|>']
    end_id = @special_ids['<|end_message|>']
    model_end_id = @special_ids['<|content_model_end_sampling|>']
    state = :between
    field = nil
    output = nil
    tool_bytes = nil
    calls = 0
    generated = 0
    flush = lambda do
      output&.finish
      output = nil
    end
    start_output = lambda do |new_field|
      flush.call
      field = new_field
      output = Citri::OpenAI::Output.new(request.stops) { |piece| yield field, piece }
    end
    catch(:stop) do
      loop do
        override = state == :thinking ? sampling.reasoning_temperature : nil
        id = sampling.sample_logits(logits, vocab: @model.vocab_size_unpadded, rng: rng, history: history,
                                    temperature: override)
        timings.record_token
        generated += 1
        history = (history + [id]).last(Sampling::HISTORY) if history
        if id == model_end_id || Vocab.eog?(@vocab, id)
          throw :stop
        elsif id == header_id
          state = :header_name
        elsif id == think_id
          start_output.call(:reasoning_content)
          state = :thinking
        elsif id == text_id
          start_output.call(:content)
          state = :content
        elsif id == tool_id
          flush.call
          field = nil
          tool_bytes = +''.b
          state = :tool
        elsif id == end_id
          if state == :tool && tool_bytes
            body = tool_bytes.force_encoding(Encoding::UTF_8).scrub
            call = conversation&.parse_call(body)
            if call
              yield :tool_calls, [call.merge(index: calls)]
              calls += 1
            else
              start_output.call(:content)
              output.write(body)
            end
            tool_bytes = nil
          end
          flush.call
          field = nil
          state = :between
        elsif state == :tool
          tool_bytes << Vocab.piece(@vocab, id)
        elsif state == :thinking || state == :content
          unless output.write(Vocab.piece(@vocab, id))
            output = nil
            throw :stop
          end
        end
        if limit && generated >= limit
          flush.call
          throw :stop
        end
        logits = engine_graph.decode_token(id, pos)
        pos += 1
      end
    end
    flush.call
    reason = if limit && generated >= limit
               'length'
             elsif calls.positive?
               'tool_calls'
             else
               'stop'
             end
    [reason, 0]
  end

  def prompt_cache = @cache

  def close
    @graph&.close
    @graph = nil
    Vocab.close(@vocab) if @vocab
    @vocab = nil
  end

  private

  def integer(name, value)
    value.is_a?(Integer) ? value : Integer(value, 10)
  rescue ArgumentError, TypeError
    raise ArgumentError, "#{name} must be an integer"
  end

  # CLI values arrive as strings; numeric strings become floats for the template.
  def parse_reasoning(value)
    return Sampling::DEFAULT_EFFORT if value.nil?
    if value.is_a?(String)
      stripped = value.strip
      return stripped if Sampling::EFFORT_LEVELS.key?(stripped)
      begin
        Float(stripped)
      rescue ArgumentError
        raise ArgumentError, "Unknown reasoning_effort: #{value}"
      end
    elsif value.is_a?(Numeric)
      Float(value)
    else
      raise ArgumentError, "Unknown reasoning_effort: #{value}"
    end
  end
end

module Citri::Engine::Inkling2
  # Entry point for `citri -e Inkling2`. The RDNA3/RDNA4 implementation lives
  # in RX7900XTX.
  def self.new(**options) = RX7900XTX.new(**options)
  def self.valid_options = RX7900XTX.valid_options
end
