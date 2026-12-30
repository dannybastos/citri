// Reference renderer for Jinja chat templates using llama.cpp's minja engine.
// Usage: jinja-render TEMPLATE.jinja < input.json
// Prints the rendered prompt without trailing newline.
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "json.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <cstdarg>
#include <cstdlib>

extern "C" void ggml_abort(const char * file, int line, const char * fmt, ...) {
    std::fprintf(stderr, "%s:%d: ", file ? file : "?", line);
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::abort();
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::cerr << "usage: jinja-render TEMPLATE.jinja < input.json\n";
        return 2;
    }
    std::ifstream tf(argv[1]);
    if (!tf) {
        std::cerr << "cannot open template\n";
        return 2;
    }
    std::stringstream buf;
    buf << tf.rdbuf();
    const std::string src = buf.str();

    std::stringstream in;
    in << std::cin.rdbuf();
    try {
        common_json inp = common_json::parse(in.str());
        jinja::lexer lexer;
        auto lexer_res = lexer.tokenize(src);
        auto prog = jinja::parse_from_tokens(lexer_res);
        jinja::context ctx(src);
        jinja::global_from_json(ctx, inp, false);
        jinja::runtime runtime(ctx);
        auto parts = jinja::runtime::gather_string_parts(runtime.execute(prog));
        std::cout << parts->as_string().str();
    } catch (const std::exception & e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
