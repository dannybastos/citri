require 'minitest/autorun'
require 'rubygems/package'
require 'tmpdir'
require_relative '../lib/citri/engine/inkling2/engine'

# US-04.4 / T-04.4.1 e T-04.4.2 — empacotamento da gem citri-inkling2:
# gemspec/Rakefile/pin, conteúdo (lib/ext/common/src/shaders), versão/changelog
# e smoke local do pacote construído.
class Inkling2GemSpecTest < Minitest::Test
  CANDIDATES = [ENV['CITRI_META_ROOT'], File.expand_path('../..', Dir.pwd), '/home/deck/workspaces/citri'].compact
  ROOT = CANDIDATES.find { |d| File.directory?(File.join(d, 'documentacao')) } || CANDIDATES.first
  SRC = File.join(ROOT, 'src')

  def gemspec_source = File.read(File.join(SRC, 'citri-inkling2.gemspec'))
  def rakefile_source = File.read(File.join(SRC, 'Rakefile'))

  def test_gemspec_rake_pin_version_and_changelog
    spec = gemspec_source
    %w[lib/citri/engine/inkling2/**/*.rb ext/citri/common/**/* shaders/inkling2/**/* src/**/*].each do |glob|
      assert_includes spec, glob, "gemspec deve empacotar #{glob}"
    end
    assert_match(/#{Regexp.escape('ext/citri/engine/inkling2/rx7900xtx')}|ext = 'ext\/citri\/engine\/inkling2\/rx7900xtx'/, spec)
    assert_includes spec, 'CHANGELOG.md'
    assert_match(/s\.version = '\d+\.\d+\.\d+'/, spec)
    assert_match(/add_dependency 'citri', '~> 0\.2', '>= 0\.2\.2'/, spec,
                 'a gem Inkling2 usa a API multi-slot do citri >= 0.2.2')
    assert File.file?(File.join(SRC, 'CHANGELOG.md')), 'CHANGELOG.md da gem deve existir'
    assert_match(/0\.1\.0/, File.read(File.join(SRC, 'CHANGELOG.md')))
    rake = rakefile_source
    assert_match(/task :gem/, rake)
    assert_match(/submodules\.pin/, rake)
    assert_match(/ENGINE_EXTS/, rake)
    assert_match(/git config -f \.gitmodules/, rake)
  end

  def test_gem_package_contains_the_required_files
    gems = Dir[File.join(SRC, 'citri-inkling2-*.gem')].sort
    refute_empty gems, 'construa a gem com `rake gem` (US-04.4/T-04.4.2)'
    gem_file = gems.last
    files = Gem::Package.new(gem_file).spec.files
    required = [
      'lib/citri/engine/inkling2/engine.rb',
      'lib/citri/engine/inkling2/rx7900xtx/prompt_cache.rb',
      'ext/citri/engine/inkling2/rx7900xtx/bindings.c',
      'ext/citri/engine/inkling2/rx7900xtx/CMakeLists.txt',
      'ext/citri/engine/inkling2/rx7900xtx/extconf.rb',
      'ext/citri/engine/inkling2/rx7900xtx/shaders.mk',
      'ext/citri/engine/inkling2/rx7900xtx/submodules.pin',
      'ext/citri/common/compute.c',
      'src/compute.c',
      'src/compute.h',
      'shaders/inkling2/attn_prep.comp',
      'shaders/inkling2/common.glsl',
      'shaders/inkling2/quant_int.glsl',
      'Rakefile',
      'CHANGELOG.md',
      'LICENSE',
      'README.md'
    ]
    required.each { |path| assert_includes files, path, "gem sem #{path}" }
    assert files.any? { |f| f.start_with?('lib/citri/engine/inkling2/') }
    assert files.any? { |f| f.start_with?('shaders/inkling2/') }
    refute files.any? { |f| f.start_with?('lib/citri/engine/qwen4/') }
    pin = Gem::Package.new(gem_file).contents
    pin_file = pin.find { |entry| entry.match?(%r{ext/citri/engine/inkling2/rx7900xtx/submodules\.pin\z}) }
    refute_nil pin_file
  end

  def test_gem_package_symlinks_and_smoke_loads_the_engine
    gems = Dir[File.join(SRC, 'citri-inkling2-*.gem')].sort
    refute_empty gems
    gem_file = gems.last
    Dir.mktmpdir('gem-smoke', File.join(SRC, 'build')) do |dir|
      pkg = Gem::Package.new(gem_file)
      pkg.extract_files(dir)
      # O smoke usa a extensão nativa já compilada no checkout, sem rede.
      File.symlink(File.join(SRC, 'build'), File.join(dir, 'build')) unless File.exist?(File.join(dir, 'build'))
      script = <<~RUBY
        require 'citri/engine/inkling2/engine'
        e = Citri::Engine::Inkling2::RX7900XTX
        abort 'missing --parallel' unless e.valid_options.keys.any? { |k| k.start_with?('--parallel') }
        abort 'missing preset' unless Citri::Engine::Inkling2::RX7900XTX::Models::PRESETS.key?('ista:iq3s')
        puts "gem-smoke ok: \#{e.valid_options.keys.size} options"
      RUBY
      out = IO.popen({ 'RUBYLIB' => [File.join(dir, 'lib'), File.join(SRC, 'lib')].join(File::PATH_SEPARATOR) },
                     [RbConfig.ruby, '-e', script], chdir: SRC, err: %i[child out], &:read)
      assert_equal 0, $?.exitstatus, out
      assert_includes out, 'gem-smoke ok'
      # Smoke de carregamento do Ruby empacotado: `ruby -c` em todos os .rb.
      bad = Dir[File.join(dir, 'lib/**/*.rb')].reject do |path|
        system(RbConfig.ruby, '-c', path, out: File::NULL, err: File::NULL)
      end
      assert_empty bad, "sintaxe inválida nos arquivos empacotados: #{bad.inspect}"
    end
  end
end
