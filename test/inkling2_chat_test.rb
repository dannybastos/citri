require 'minitest/autorun'
require 'json'
require_relative '../lib/citri/engine/inkling2/rx7900xtx/chat'

class Inkling2ChatTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX
  FIXTURES = JSON.parse(File.read(File.expand_path('fixtures/inkling2_chat.json', __dir__)))

  def test_matches_reference_jinja_rendering
    FIXTURES.each do |fixture|
      input = fixture.fetch('input')
      reasoning = input.key?('reasoning_effort') ? input['reasoning_effort'] : nil
      if fixture.key?('error')
        error = assert_raises(ArgumentError, fixture.fetch('name')) do
          chat = Q::Chat.new(input.fetch('messages'), input.fetch('tools', []))
          chat.render(reasoning_effort: reasoning)
        end
        assert_includes error.message, fixture.fetch('error'), fixture.fetch('name')
      else
        chat = Q::Chat.new(input.fetch('messages'), input.fetch('tools', []))
        prompt = chat.render(reasoning_effort: reasoning)
        assert_equal fixture.fetch('prompt'), prompt, fixture.fetch('name')
      end
    end
  end

  def test_normalizes_openai_tool_call_arguments_json_strings
    message = {'role' => 'assistant', 'content' => '', 'tool_calls' => [
      {'id' => 'c1', 'type' => 'function', 'function' => {'name' => 'f', 'arguments' => '{"b":1,"a":2}'}}
    ]}
    chat = Q::Chat.new([message], [{'type' => 'function', 'function' => {'name' => 'f'}}])
    assert_includes chat.render, '{"name":"f","args":{"a":2,"b":1}}'
    bad = {'role' => 'assistant', 'tool_calls' => [{'id' => 'c1', 'type' => 'function', 'function' => {'name' => 'f', 'arguments' => '{bad'}}]}
    error = assert_raises(ArgumentError) { Q::Chat.new([bad], []) }
    assert_includes error.message, 'Failed to parse tool call arguments as JSON'
  end

  def test_maps_developer_role_to_system
    chat = Q::Chat.new([{'role' => 'developer', 'content' => 'rule'}, {'role' => 'user', 'content' => 'hi'}])
    assert_equal '<|message_system|><|content_text|>rule<|end_message|>' \
                 '<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>' \
                 '<|message_user|><|content_text|>hi<|end_message|>', chat.render
  end

  def test_prompt_uses_sampling_reasoning_effort
    chat = Q::Chat.new([{'role' => 'user', 'content' => 'hi'}])
    prompt = chat.prompt(Q::Sampling.new(reasoning: 'none'))
    assert_equal '<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>' \
                 '<|message_user|><|content_text|>hi<|end_message|>', prompt
  end

  def test_tracks_images_and_renders_marker
    chat = Q::Chat.new([{'role' => 'user', 'content' => [{'type' => 'image_url', 'image_url' => {'url' => 'data:image/png;base64,AA=='}}]}])
    prompt = chat.render
    assert_includes prompt, '<|message_user|><|content_image|><|unused_200054|><|end_message|>'
    assert_predicate chat, :has_images?
  end

  def test_parses_tool_call_body
    chat = Q::Chat.new([{'role' => 'user', 'content' => 'x'}], [{'type' => 'function', 'function' => {'name' => 'busca'}}])
    call = chat.parse_call('{"name":"busca","args":{"q":"x","n":2}}')
    assert_equal 'function', call[:type]
    assert_equal 'busca', call.dig(:function, :name)
    assert_equal({'q' => 'x', 'n' => 2}, JSON.parse(call.dig(:function, :arguments)))
    assert_match(/\Acall_\h+\z/, call[:id])
    assert_nil chat.parse_call('{"name":"unknown","args":{}}')
    assert_nil chat.parse_call('not json')
    assert_nil chat.parse_call('{"name":"busca","args":[]}')
  end

  def test_parses_generated_blocks
    text = '<|message_model|><|content_thinking|>penso<|end_message|>' \
           '<|message_model|><|content_text|>olá<|end_message|>' \
           '<|message_model|>busca<|content_invoke_tool_json|>{"name":"busca","args":{"q":"x"}}<|end_message|>' \
           '<|content_model_end_sampling|>'
    parsed = Q::Chat.parse_output(text)
    assert_equal 'penso', parsed.reasoning_content
    assert_equal 'olá', parsed.content
    assert_equal [{name: 'busca', arguments: {'q' => 'x'}}], parsed.tool_calls

    cut = Q::Chat.parse_output('<|message_model|><|content_thinking|>ainda pensando')
    assert_equal 'ainda pensando', cut.reasoning_content
    assert_equal '', cut.content
    assert_empty cut.tool_calls

    assert_equal ['parte final', '', []], begin
      parsed = Q::Chat.parse_output('<|message_model|><|content_text|>parte final')
      [parsed.content, parsed.reasoning_content, parsed.tool_calls]
    end
  end
end
