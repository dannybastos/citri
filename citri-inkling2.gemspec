ext = 'ext/citri/engine/inkling2/rx7900xtx'

Gem::Specification.new do |s|
  s.name = 'citri-inkling2'
  s.version = '0.1.0'
  s.summary = 'Citri engine for Inkling-2-Mini on RDNA3/RDNA4 Radeons (Vulkan)'
  s.description = 'Installing builds the engine: it fetches the pinned llama.cpp and Inkling2 commits and needs ' \
                  'Git with Git LFS, CMake, C and C++ compilers with OpenMP, Vulkan headers and loader, glslc, SPIR-V Tools and unzip.'
  s.authors = ['Kazuho Oku']
  s.license = 'MIT'
  s.homepage = 'https://github.com/kazuho/citri-inkling2'
  s.metadata = {'source_code_uri' => 'https://github.com/kazuho/citri-inkling2',
                'changelog_uri' => 'https://github.com/kazuho/citri-inkling2/blob/main/CHANGELOG.md'}
  s.required_ruby_version = '>= 3.2'
  raise "Run rake gem to pin the submodules in #{ext}/submodules.pin" unless File.file?("#{ext}/submodules.pin")
  s.files = Dir['lib/citri/engine/inkling2/**/*.rb', "#{ext}/**/*", 'ext/citri/common/**/*', 'shaders/inkling2/**/*',
                'src/**/*', 'Rakefile', 'LICENSE', 'README.md', 'CHANGELOG.md']
  s.extensions = ["#{ext}/extconf.rb"]
  s.add_dependency 'citri', '~> 0.2', '>= 0.2.2'
  # gem install runs rake compile.
  s.add_dependency 'rake', '~> 13.0'
end
