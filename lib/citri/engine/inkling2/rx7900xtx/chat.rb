require_relative 'base'
require_relative 'sampling'
require_relative 'template_json'
require 'base64'
require 'json'
require 'securerandom'

class Citri::Engine::Inkling2::RX7900XTX
  # Renders Inkling-2-Mini chat turns the way the GGUF's Jinja template does
  # (thinking effort header, tool declarations, message blocks with reasoning,
  # text, images and tool calls) and parses generated blocks and tool calls.
  class Chat
    ROLE_TOKENS = {
      'user' => '<|message_user|>',
      'assistant' => '<|message_model|>',
      'system' => '<|message_system|>',
      'tool' => '<|message_tool|>'
    }.freeze
    IMAGE = '<|content_image|><|unused_200054|>'.freeze
    HEADER = '<|message_model|>'.freeze
    THINK = '<|content_thinking|>'.freeze
    TEXT = '<|content_text|>'.freeze
    TOOL_JSON = '<|content_invoke_tool_json|>'.freeze
    END_TAG = '<|end_message|>'.freeze
    MODEL_END = '<|content_model_end_sampling|>'.freeze
    Parsed = Struct.new(:reasoning_content, :content, :tool_calls, keyword_init: true)

    attr_reader :tools, :schemas
    # The image references (image_url values) of the last prompt, in order.
    attr_reader :images

    def initialize(messages, tools = [], choice: 'auto')
      raise ArgumentError, 'messages must be an array' unless messages.is_a?(Array)
      raise ArgumentError, 'tools must be an array' unless tools.is_a?(Array)
      raise ArgumentError, 'tool_choice must be auto, none or required' unless %w[auto none required].include?(choice)
      @choice = choice
      @tools = normalize_tools(tools)
      @messages = messages.map { |message| normalize_message(message) }
      @schemas = @tools.to_h { |spec| [spec['name'], spec['parameters'].fetch('properties', {})] }
      @images = []
    end

    def has_images? = @images.any?

    # Images arrive inline as data URLs: the server fetches nothing.
    def self.image_bytes(image)
      url = image.is_a?(Hash) ? image['url'] : image
      match = %r{\Adata:image/[\w.+-]+;base64,(.*)\z}m.match(url.to_s)
      raise ArgumentError, 'expected an image as a base64 data URL' unless match
      bytes = begin
        Base64.strict_decode64(match[1])
      rescue ArgumentError
        raise ArgumentError, 'invalid base64 image data URL'
      end
      raise ArgumentError, 'empty image data URL' if bytes.empty?
      bytes
    end

    # The prompt for a Sampling (reasoning effort included).
    def prompt(sampling)
      render(reasoning_effort: sampling.reasoning)
    end

    # appends nothing beyond what the GGUF template outputs for these messages.
    def render(reasoning_effort: nil)
      @images = []
      out = +''
      unless @tools.empty?
        out << '<|message_system|>tool_declare<|content_xml|>'
        out << TemplateJson.dump(@tools, sort_keys: true, item_sep: ',', key_sep: ':')
        out << END_TAG
      end
      emitted = false
      @messages.each do |message|
        if !emitted && message['role'] != 'system'
          out << effort_block(reasoning_effort)
          emitted = true
        end
        out << render_message(message)
      end
      out << effort_block(reasoning_effort) unless emitted
      out
    end

    # Parses the JSON after <|content_invoke_tool_json|>. Returns nil unless the
    # body names a declared tool and carries an args object.
    def parse_call(text)
      data = JSON.parse(text)
      return unless data.is_a?(Hash)
      name = data['name']
      args = data.key?('args') && !data['args'].nil? ? data['args'] : {}
      return unless name.is_a?(String) && args.is_a?(Hash)
      return unless @schemas.key?(name)
      {id: "call_#{SecureRandom.hex(10)}", type: 'function',
       function: {name: name, arguments: JSON.generate(args)}}
    rescue JSON::ParserError
      nil
    end

    # Splits generated text into thinking, text and tool-call blocks. An
    # unfinished final block yields the bytes seen so far.
    def self.parse_output(text)
      reasoning = +''
      content = +''
      calls = []
      cursor = 0
      while (header = text.index(HEADER, cursor))
        start = header + HEADER.size
        marker, marker_pos = [THINK, TEXT, TOOL_JSON].map { |m| [m, text.index(m, start)] }
                                                      .select { |_, pos| pos }
                                                      .min_by { |_, pos| pos }
        break unless marker
        body_start = marker_pos + marker.size
        finish = text.index(END_TAG, body_start)
        body = finish ? text[body_start...finish] : text[body_start..]
        case marker
        when THINK then reasoning << body
        when TEXT then content << body
        when TOOL_JSON
          begin
            data = JSON.parse(body)
            if data.is_a?(Hash) && data['name'].is_a?(String)
              args = data['args'].nil? ? {} : data['args']
              calls << {name: data['name'], arguments: args} if args.is_a?(Hash)
            end
          rescue JSON::ParserError
            # cut-off tool call body
          end
        end
        break unless finish
        cursor = finish + END_TAG.size
        cursor += 1 while text[cursor] == "\n" || text[cursor] == ' '
      end
      Parsed.new(reasoning_content: reasoning, content: content, tool_calls: calls)
    end

    private

    def effort_block(reasoning_effort)
      num = Sampling.effort_number(reasoning_effort)
      "<|message_system|><|content_text|>Thinking effort level: #{Sampling.format_effort_number(num)}#{END_TAG}"
    end

    def truthy?(value)
      case value
      when nil, false then false
      when String, Array, Hash then !value.empty?
      when Numeric then !value.zero?
      else true
      end
    end

    def normalize_message(message)
      raise ArgumentError, 'invalid chat message' unless message.is_a?(Hash)
      role = message['role']
      role = 'system' if role == 'developer'
      raise ArgumentError, "Unknown message role: #{message['role']}" unless ROLE_TOKENS.key?(role)
      content = message['content']
      content = '' if content.nil? && role == 'assistant' && truthy?(message['tool_calls'])
      unless content.nil? || content.is_a?(String) || content.is_a?(Array)
        raise ArgumentError, 'expected text message content'
      end
      normalized = message.merge('role' => role, 'content' => content)
      unless content
        raise ArgumentError, 'expected text message content' if role != 'assistant'
      end
      if (calls = message['tool_calls'])
        raise ArgumentError, 'tool_calls must be an array' unless calls.is_a?(Array)
        normalized['tool_calls'] = calls.map { |call| normalize_call(call) }
      end
      normalized
    end

    def normalize_call(call)
      raise ArgumentError, 'invalid assistant tool call' unless call.is_a?(Hash)
      fn = call['function']
      raise ArgumentError, 'tool call function name must be a string' unless fn.is_a?(Hash) && fn['name'].is_a?(String)
      args = fn['arguments']
      if args.is_a?(String)
        begin
          args = JSON.parse(args)
        rescue JSON::ParserError => e
          raise ArgumentError, "Failed to parse tool call arguments as JSON: #{e.message}"
        end
      end
      args = {} unless truthy?(args)
      raise ArgumentError, 'tool call arguments must be an object' unless args.is_a?(Hash)
      call.merge('function' => fn.merge('arguments' => args))
    end

    def normalize_tools(tools)
      tools.map do |tool|
        raise ArgumentError, 'expected a function tool definition' unless tool.is_a?(Hash)
        fn = tool.key?('function') ? tool['function'] : tool
        raise ArgumentError, 'expected a function tool definition' unless fn.is_a?(Hash)
        name = fn['name']
        raise ArgumentError, 'tool name must be a string' unless name.is_a?(String)
        description = truthy?(fn['description']) ? fn['description'] : ''
        parameters = truthy?(fn['parameters']) ? fn['parameters'] : {}
        type = truthy?(tool['type']) ? tool['type'] : 'function'
        raise ArgumentError, 'tool description must be a string' unless description.is_a?(String)
        raise ArgumentError, 'tool parameters must be an object' unless parameters.is_a?(Hash)
        raise ArgumentError, 'tool type must be a string' unless type.is_a?(String)
        {'description' => description, 'name' => name, 'parameters' => parameters, 'type' => type}
      end
    end

    def render_message(message)
      role = message['role']
      header = ROLE_TOKENS.fetch(role)
      if role == 'tool'
        if truthy?(message['name'])
          header += message['name'].to_s
        elsif truthy?(message['tool_call_id'])
          id = message['tool_call_id']
          @messages.each do |previous|
            next unless previous['role'] == 'assistant' && truthy?(previous['tool_calls'])
            previous['tool_calls'].each do |call|
              fn = call['function']
              header += fn['name'].to_s if call.key?('id') && call['id'] == id && fn.key?('name')
            end
          end
        end
      elsif role == 'assistant' && truthy?(message['name'])
        header += message['name'].to_s
      end

      out = +''
      if role == 'assistant' && truthy?(message['reasoning_content'])
        out << header << THINK << message['reasoning_content'].to_s << END_TAG
      end
      content = message['content']
      if content.is_a?(String) &&
         (truthy?(content) || !(role == 'assistant' && (truthy?(message['tool_calls']) || truthy?(message['reasoning_content']))))
        out << header << TEXT << content << END_TAG
      elsif truthy?(content)
        raise ArgumentError, 'expected an array of content parts' unless content.is_a?(Array)
        content.each do |part|
          if part.is_a?(String)
            out << header << TEXT << part << END_TAG
          elsif part.is_a?(Hash)
            type = part['type']
            if !part.key?('type') || %w[text input_text].include?(type)
              text = part['text'].is_a?(String) ? part['text'] : ''
              out << header << TEXT << text << END_TAG
            elsif %w[image input_image image_url].include?(type)
              raise ArgumentError, 'Image content is only supported for user and tool messages' unless %w[user tool].include?(role)
              @images << (part['image_url'] || part['url'])
              out << header << IMAGE << END_TAG
            elsif %w[audio input_audio audio_url].include?(type)
              raise ArgumentError, 'Inkling 2 does not accept audio input'
            else
              raise ArgumentError, "Unsupported content part type: #{type}"
            end
          else
            raise ArgumentError, 'invalid content part'
          end
        end
      end

      if role == 'assistant' && truthy?(message['tool_calls'])
        message['tool_calls'].each do |call|
          fn = call['function']
          raise ArgumentError, 'tool call function name must be a string' unless fn['name'].is_a?(String)
          if truthy?(message['name']) && message['name'] != fn['name']
            raise ArgumentError, "assistant name #{message['name']} does not match its tool call #{fn['name']}"
          end
          args = truthy?(fn['arguments']) ? fn['arguments'] : {}
          raise ArgumentError, 'tool call arguments must be an object' unless args.is_a?(Hash)
          out << HEADER << fn['name'] << TOOL_JSON
          out << '{"name":' << TemplateJson.dump(fn['name'], sort_keys: true, item_sep: ',', key_sep: ':') << ',"args":{'
          args.keys.sort.each_with_index do |key, i|
            out << ',' if i.positive?
            out << TemplateJson.dump(key) << ':'
            out << TemplateJson.dump(args[key], sort_keys: false, item_sep: ',', key_sep: ':')
          end
          out << '}}' << END_TAG
        end
      end
      out << MODEL_END if role == 'assistant'
      out
    end
  end
end
