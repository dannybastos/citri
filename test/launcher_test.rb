require 'minitest/autorun'
require 'tmpdir'
require 'fileutils'
require_relative '../lib/citri/launcher'

class LauncherTest < Minitest::Test
  def test_engine_loaded_from_model_engine_rb
    hardware = Citri::Launcher.load_engine('Qwen4/RX7900XTX')
    assert_equal Citri::Engine::Qwen4::RX7900XTX, hardware
    engine = Citri::Launcher.load_engine('Qwen4')
    assert_equal Citri::Engine::Qwen4, engine
    assert_respond_to engine, :new
    assert_includes engine.valid_options.keys, '-m, --model SPEC'
  end

  def test_inkling2_engine_loaded_from_model_engine_rb
    engine = Citri::Launcher.load_engine('Inkling2')
    assert_equal Citri::Engine::Inkling2, engine
    assert_respond_to engine, :new
    assert_includes engine.valid_options.keys, '-m, --model SPEC'
    assert_equal Citri::Engine::Inkling2::RX7900XTX, Citri::Launcher.load_engine('Inkling2/RX7900XTX')
  end

  def test_legacy_model_hardware_layout_still_loads
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'citri', 'engine', 'legacy')
      FileUtils.mkdir_p(path)
      File.write(File.join(path, 'card.rb'), <<~RUBY)
        module Citri
          module Engine
            module Legacy
              class Card
                def self.valid_options = {}
              end
            end
          end
        end
      RUBY
      $LOAD_PATH.unshift(dir)
      begin
        klass = Citri::Launcher.load_engine('Legacy/Card')
        assert_equal Citri::Engine::Legacy::Card, klass
      ensure
        $LOAD_PATH.delete(dir)
      end
    end
  end
end
