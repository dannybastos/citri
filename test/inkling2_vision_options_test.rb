require 'minitest/autorun'
require_relative '../lib/citri/engine/inkling2/engine'
require_relative '../lib/citri/launcher'
require_relative 'inkling2_vision_fixture'

# US-03.4 / T-03.4.1 — opção --mmproj no engine/launcher/--help e
# properties.modalities.vision refletindo o projetor ativo.
class Inkling2VisionOptionsTest < Minitest::Test
  Q = Citri::Engine::Inkling2::RX7900XTX

  def test_options_help_and_launcher_accept_mmproj
    options = Citri::Engine::Inkling2.valid_options
    key = options.keys.find { |k| k.start_with?('--mmproj') }
    refute_nil key, 'opção --mmproj ausente em valid_options'
    assert_match(/vision|projector|mmproj/i, options[key])
    assert_match(/mmproj|ista:mmproj/i, options[key])
    help = Citri::Launcher.help(Citri::Engine::Inkling2)
    assert_includes help, '--mmproj'
    _launcher, parsed = Citri::Launcher.parse(['-e', 'Inkling2', '--mmproj', '/tmp/projector.gguf'])
    assert_equal '/tmp/projector.gguf', parsed[:mmproj]
    _launcher, parsed = Citri::Launcher.parse(['-e', 'Inkling2', '--mmproj=ista:mmproj'])
    assert_equal 'ista:mmproj', parsed[:mmproj]
  end

  def test_properties_modalities_vision_reflects_the_active_mmproj
    skip 'modelo/mmproj locais ausentes (CITRI_INKLING2_MMPROJ/CITRI_INKLING2_MODEL)' \
      unless File.file?(VisionFixture::MMPROJ) && File.file?(VisionFixture::MODEL)
    without = Q.new(model: VisionFixture::MODEL, context_size: 4096)
    assert_equal({vision: false, audio: false, video: false}, without.properties[:modalities])
    without.close
    with = Q.new(model: VisionFixture::MODEL, mmproj: VisionFixture::MMPROJ, context_size: 4096)
    assert_equal({vision: true, audio: false, video: false}, with.properties[:modalities])
    with.close
  end

  def test_prepare_accepts_an_image_with_the_real_mmproj
    skip 'modelo/mmproj locais ausentes (CITRI_INKLING2_MMPROJ/CITRI_INKLING2_MODEL)' \
      unless File.file?(VisionFixture::MMPROJ) && File.file?(VisionFixture::MODEL)
    engine = Q.new(model: VisionFixture::MODEL, mmproj: VisionFixture::MMPROJ, context_size: 4096)
    url = VisionFixture.data_url(VisionFixture.png(40, 40))
    request = Citri::OpenAI::Request.new(
      chat: true, sampling: {temperature: 0.0}, seed: 1, stops: [], reuse: true, cache_key: nil,
      data: {'messages' => [{'role' => 'user',
                             'content' => [{'type' => 'text', 'text' => 'cor?'},
                                           {'type' => 'image_url', 'image_url' => {'url' => url}}]}]}
    )
    prepared = engine.prepare(request)
    assert_equal 1, prepared.ids.count(&:negative?)
    assert_equal 1, prepared.images.size
    assert_equal prepared.ids.size, prepared.prompt_tokens
    assert_includes prepared.ids, 200005
    refute_includes prepared.ids, 200054
  ensure
    engine&.close
  end
end
