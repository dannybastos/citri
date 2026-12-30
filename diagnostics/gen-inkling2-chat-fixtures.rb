#!/usr/bin/env ruby
# Regenerates test/fixtures/inkling2_chat.json using llama.cpp's minja renderer.
# Build build/jinja-render first (see diagnostics/jinja-render.cpp), then run
#   ruby diagnostics/gen-inkling2-chat-fixtures.rb
require 'json'
require 'open3'

ROOT = File.expand_path('..', __dir__)
TEMPLATE = File.join(ROOT, 'deps/llama.cpp/models/templates/thinkingmachines-Inkling-2-Small.jinja')
RENDERER = File.join(ROOT, 'build/jinja-render')

CASES = [
  ['simple_user_high', {messages: [{role: 'user', content: 'oi'}], reasoning_effort: 'high'}],
  ['default_effort_when_absent', {messages: [{role: 'user', content: 'oi'}]}],
  ['system_then_user_none', {messages: [{role: 'system', content: 'You are helpful.'}, {role: 'user', content: 'oi'}], reasoning_effort: 'none'}],
  ['system_only_emits_effort_at_end', {messages: [{role: 'system', content: 'sys'}], reasoning_effort: 'medium'}],
  ['empty_messages_emits_effort', {messages: [], reasoning_effort: 'low'}],
  ['effort_minimal', {messages: [{role: 'user', content: 'x'}], reasoning_effort: 'minimal'}],
  ['effort_low', {messages: [{role: 'user', content: 'x'}], reasoning_effort: 'low'}],
  ['effort_medium', {messages: [{role: 'user', content: 'x'}], reasoning_effort: 'medium'}],
  ['effort_high', {messages: [{role: 'user', content: 'x'}], reasoning_effort: 'high'}],
  ['effort_xhigh', {messages: [{role: 'user', content: 'x'}], reasoning_effort: 'xhigh'}],
  ['effort_max', {messages: [{role: 'user', content: 'x'}], reasoning_effort: 'max'}],
  ['effort_trimmed_name', {messages: [{role: 'user', content: 'x'}], reasoning_effort: ' low '}],
  ['effort_numeric_zero', {messages: [{role: 'user', content: 'x'}], reasoning_effort: 0}],
  ['effort_numeric_half', {messages: [{role: 'user', content: 'x'}], reasoning_effort: 0.5}],
  ['effort_numeric_alpha', {messages: [{role: 'user', content: 'x'}], reasoning_effort: 0.95}],
  ['effort_numeric_max', {messages: [{role: 'user', content: 'x'}], reasoning_effort: 0.99}],
  ['effort_invalid_name', {messages: [{role: 'user', content: 'x'}], reasoning_effort: 'bogus'}, 'Unknown reasoning_effort: bogus'],
  ['effort_out_of_range_high', {messages: [{role: 'user', content: 'x'}], reasoning_effort: 1.0}, 'reasoning_effort must be in [0.0, 0.99]'],
  ['effort_out_of_range_low', {messages: [{role: 'user', content: 'x'}], reasoning_effort: -0.1}, 'reasoning_effort must be in [0.0, 0.99]'],

  ['tools_declare_defaults', {
    messages: [{role: 'user', content: 'hi'}],
    tools: [
      {name: 'bare', description: nil},
      {type: 'function', function: {name: 'full', description: 'Busca <itens> & "mais" ç', parameters: {
        type: 'object', properties: {query: {type: 'string', description: 'texto'}, limit: {type: 'number', default: 1.0},
                                     tiny: {type: 'number', default: 1e-05}, big: {type: 'number', default: 1e16},
                                     options: {type: 'array', items: {type: 'object', required: ['z', 'a']}}},
        required: ['query']
      }}}
    ]
  }],
  ['tools_declare_note_type', {messages: [{role: 'user', content: 'hi'}],
                               tools: [{name: 't', type: 'custom', parameters: {type: 'object'}}]}],

  ['assistant_reasoning_and_text', {messages: [
    {role: 'user', content: 'q'},
    {role: 'assistant', reasoning_content: 'penso', content: 'resposta'},
    {role: 'user', content: 'outra'}
  ], reasoning_effort: 'high'}],
  ['assistant_empty_content_no_tools', {messages: [{role: 'assistant', content: ''}]}],
  ['assistant_reasoning_only', {messages: [{role: 'assistant', reasoning_content: 'só penso'}]}],
  ['user_empty_content', {messages: [{role: 'user', content: ''}]}],
  ['assistant_tool_call', {
    messages: [
      {role: 'user', content: 'call'},
      {role: 'assistant', reasoning_content: 'preciso chamar', content: '', tool_calls: [
        {id: 'c1', type: 'function', function: {name: 'busca', arguments: {z: 1, a: {z: '<&>', 'é' => 1e-05}, f: 1.0, list: [true, nil, 'x']}}}
      ]}
    ],
    tools: [{type: 'function', function: {name: 'busca', parameters: {type: 'object'}}}]
  }],
  ['assistant_tool_call_missing_args', {
    messages: [{role: 'assistant', tool_calls: [{id: 'c9', type: 'function', function: {name: 'f'}}]}],
    tools: [{type: 'function', function: {name: 'f'}}]
  }],
  ['assistant_name_rendered', {messages: [{role: 'assistant', name: 'bot', content: 'oi'}]}],
  ['assistant_name_mismatch_tool_call', {
    messages: [{role: 'assistant', name: 'bot', tool_calls: [{id: 'c1', type: 'function', function: {name: 'f', arguments: {}}}]}],
    tools: [{type: 'function', function: {name: 'f'}}]
  }, 'does not match its tool call'],
  ['assistant_tool_call_bad_name', {
    messages: [{role: 'assistant', tool_calls: [{id: 'c1', type: 'function', function: {name: 3, arguments: {}}}]}]
  }, 'tool call function name must be a string'],
  ['assistant_tool_call_bad_args', {
    messages: [{role: 'assistant', tool_calls: [{id: 'c1', type: 'function', function: {name: 'f', arguments: [1, 2]}}]}]
  }, 'tool call arguments must be an object'],

  ['tool_message_with_name', {messages: [{role: 'user', content: 'q'}, {role: 'tool', name: 'busca', content: 'resultado'}]}],
  ['tool_message_with_tool_call_id', {messages: [
    {role: 'assistant', tool_calls: [{id: 'call_1', type: 'function', function: {name: 'busca', arguments: {}}}]},
    {role: 'tool', tool_call_id: 'call_1', content: 'ok'}
  ]}],
  ['tool_message_unknown_tool_call_id', {messages: [{role: 'tool', tool_call_id: 'nope', content: 'ok'}]}],
  ['tool_message_empty_content', {messages: [{role: 'tool', name: 'f', content: ''}]}],

  ['content_parts_user', {messages: [{role: 'user', content: [
    {type: 'text', text: 'a'},
    {type: 'input_text', text: 'b'},
    {type: 'image_url', image_url: {url: 'data:image/png;base64,AA=='}},
    'string part',
    {text: 'no type'}
  ]}]}],
  ['content_parts_tool_image', {messages: [{role: 'tool', name: 'f', content: [{type: 'image', image_url: {url: 'x'}}]}]}],
  ['content_parts_assistant_image', {messages: [{role: 'assistant', content: [{type: 'image_url', image_url: {url: 'x'}}]}]},
   'Image content is only supported for user and tool messages'],
  ['content_parts_audio', {messages: [{role: 'user', content: [{type: 'input_audio'}]}]}, 'Inkling 2 does not accept audio input'],
  ['content_parts_unknown', {messages: [{role: 'user', content: [{type: 'video'}]}]}, 'Unsupported content part type: video'],
  ['unknown_role', {messages: [{role: 'bogus', content: 'x'}]}, 'Unknown message role: bogus'],

  ['full_conversation', {messages: [
    {role: 'system', content: 'sys'},
    {role: 'user', content: 'q1'},
    {role: 'assistant', reasoning_content: 'r1', content: 'a1', tool_calls: [{id: 'c1', type: 'function', function: {name: 'f', arguments: {x: 'y'}}}]},
    {role: 'tool', tool_call_id: 'c1', content: 'tool out'},
    {role: 'assistant', reasoning_content: 'r2', content: 'final'}
  ], tools: [{type: 'function', function: {name: 'f', description: 'd', parameters: {type: 'object', properties: {x: {type: 'string'}}}}}], reasoning_effort: 'xhigh'}]
]

output = CASES.map do |name, input, expected_error|
  stdout, stderr, status = Open3.capture3(RENDERER, TEMPLATE, stdin_data: JSON.generate(input))
  if expected_error
    raise "#{name}: expected error #{expected_error.inspect} but rendered #{stdout.inspect}" if status.success?
    raise "#{name}: error output missing #{expected_error.inspect}: #{stderr}" unless stderr.include?(expected_error)
    {name: name, input: input, error: expected_error}
  else
    raise "#{name}: failed: #{stderr}" unless status.success?
    {name: name, input: input, prompt: stdout}
  end
end

path = File.join(ROOT, 'test/fixtures/inkling2_chat.json')
require 'fileutils'
FileUtils.mkdir_p(File.dirname(path))
File.write(path, JSON.pretty_generate(output) + "\n")
puts "#{output.size} cases written to #{path}"
