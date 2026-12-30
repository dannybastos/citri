require 'etc'
require 'rbconfig'

JOBS = ENV.fetch('JOBS', [Etc.nprocessors, 8].min).to_s
NATIVE_BUILD = 'build/citri-native'
LLAMA_SRC = 'deps/llama.cpp'
LLAMA_BUILD = File.expand_path(ENV.fetch('LLAMA_BUILD', 'build/llama-vulkan'))

task :submodule do
  abort 'Initialize llama.cpp with git submodule update --init' unless File.file?("#{LLAMA_SRC}/CMakeLists.txt")
end

ENGINE_EXTS = {
  'ext/citri/engine/qwen4/rx7900xtx' => ['build/citri-native', 'citri_qwen4_rx7900xtx'],
  'ext/citri/engine/inkling2/rx7900xtx' => ['build/citri-native-inkling2', 'citri_inkling2_rx7900xtx']
}.freeze

desc 'Build the Ruby extensions with statically linked llama.cpp and ggml'
# GGML_NATIVE is explicit: gem install sets SOURCE_DATE_EPOCH, which turns it off.
task native: :submodule do
  options = []
  %w[RUBY_HEADER_DIR RUBY_ARCH_HEADER_DIR].each do |key|
    options << "-D#{key}=#{ENV.fetch(key)}" if ENV.key?(key)
  end
  ENGINE_EXTS.each do |dir, (build, target)|
    next unless File.file?("#{dir}/CMakeLists.txt")
    sh 'cmake', '-S', dir, '-B', build, '-DCMAKE_BUILD_TYPE=Release', '-DGGML_NATIVE=ON',
       "-DRUBY_HEADER_HINT=#{RbConfig::CONFIG.fetch('rubyhdrdir')}",
       "-DRUBY_ARCH_HEADER_HINT=#{RbConfig::CONFIG.fetch('rubyarchhdrdir')}",
       "-DRUBY_DLEXT=#{RbConfig::CONFIG.fetch('DLEXT')}", *options
    sh 'cmake', '--build', build, '--parallel', JOBS, '--target', target
  end
end

desc 'Compile Vulkan shaders and quantization tables'
task shaders: :submodule do
  ENGINE_EXTS.each_key do |dir|
    mk = "#{dir}/shaders.mk"
    next unless File.file?(mk)
    sh 'make', '-f', mk, '-j', JOBS, 'all'
  end
end

desc 'Build Citri'
task compile: [:native, :shaders]
task default: :compile

desc 'Compile the extra shaders for diagnostics and experimental benchmark modes'
task diagnostics: :native do
  sh 'make', '-f', 'diagnostics/shaders.mk', '-j', JOBS, 'diagnostics'
end

desc 'Build the optional HIP compute-unit diagnostic'
task :hip do
  sh 'make', '-f', 'diagnostics/shaders.mk', 'build/bench-cu-split'
end

desc 'Build the optional llama.cpp Vulkan comparison tools (LLAMA_BUILD can select an existing build)'
task reference: :submodule do
  unless ENV.key?('LLAMA_BUILD')
    sh 'cmake', '-S', LLAMA_SRC, '-B', LLAMA_BUILD, '-DCMAKE_BUILD_TYPE=Release',
       '-DBUILD_SHARED_LIBS=ON', '-DGGML_VULKAN=ON', '-DLLAMA_BUILD_TESTS=OFF',
       '-DLLAMA_BUILD_EXAMPLES=ON', '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_BUILD_APP=OFF'
    sh 'cmake', '--build', LLAMA_BUILD, '--parallel', JOBS, '--target', 'llama-debug', 'llama-completion', 'llama-server'
  end
  mkdir_p 'build'
  libdir = File.join(LLAMA_BUILD, 'bin')
  cxx = [ENV.fetch('CXX', 'c++'), '-O2', "-I#{LLAMA_SRC}/include", "-I#{LLAMA_SRC}/ggml/include"]
  libs = ["-L#{libdir}", "-Wl,-rpath,#{libdir}"]
  sh(*cxx, 'diagnostics/reference-logits.cpp', '-o', 'build/reference-logits', *libs, '-lllama', '-lggml', '-lggml-base')
  sh(*cxx, 'diagnostics/bench-matvec.cpp', '-o', 'build/bench-matvec', *libs, '-lggml-vulkan', '-lggml-base')
end

desc 'Prepare the bundled llama.cpp chat UI for citri --listen'
task :chat_ui do
  abort 'Initialize llama.cpp with git submodule update --init' unless File.file?("#{LLAMA_SRC}/CMakeLists.txt")
  src = File.expand_path(LLAMA_SRC)
  dest = File.expand_path('build/citri-ui')
  mkdir_p dest
  Dir.chdir(src) do
    sh 'cmake', "-DLLAMA_SOURCE_DIR=#{src}", "-DUI_SOURCE_DIR=#{src}/ui/apps/chat",
       "-DUI_BINARY_DIR=#{dest}", '-DHF_BUCKET=ggml-org/llama-ui', '-DHF_ENABLED=ON',
       '-P', "#{src}/scripts/ui-assets.cmake"
  end
  abort 'Chat UI unavailable. Build ui/apps/chat/dist in deps/llama.cpp or retry rake chat_ui.' unless
    [dest, "#{src}/ui/apps/chat"].any? { |dir| File.file?("#{dir}/dist/index.html") }
  # The gem ships the built UI with its license, but no llama.cpp source.
  cp "#{src}/ui/apps/chat/LICENSE", "#{dest}/LICENSE"
end

desc 'Run the Ruby tests, with the citri core checked out next to this repository or else the installed gem'
task test: :native do
  core = File.expand_path('../citri/lib', __dir__)
  if File.directory?(core)
    ENV['RUBYLIB'] = [core, ENV['RUBYLIB']].compact.join(File::PATH_SEPARATOR)
  else
    # Fail here if no installed core is recent enough (as the gemspec requires).
    gem 'citri', '~> 0.1', '>= 0.1.4'
  end
  Dir['test/*_test.rb'].sort.each { |file| ruby file }
end

desc 'Build the gems; each pins the committed submodule commits, which gem install fetches'
task :gem do
  pins = `git config -f .gitmodules --get-regexp '^submodule\\..*\\.path$'`.lines.map do |line|
    key, path = line.split
    url = `git config -f .gitmodules #{key.delete_suffix('.path')}.url`.strip
    commit = `git rev-parse HEAD:#{path}`.strip
    abort "No commit pinned for #{path}" unless commit.match?(/\A\h{40}\z/)
    "#{path} #{url} #{commit}\n"
  end
  ENGINE_EXTS.each_key do |dir|
    File.write("#{dir}/submodules.pin", pins.join) if File.directory?(dir)
  end
  Dir['citri-*.gemspec'].sort.each { |spec| sh 'gem', 'build', spec }
end
