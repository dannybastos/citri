#include "bindings.h"

// The engine class is defined in Ruby before this library loads; its native
// classes nest under it so that other engines' libraries can coexist.
void Init_citri_inkling2_rx7900xtx(void) {
    VALUE citri = rb_path2class("Citri::Engine::Inkling2::RX7900XTX");
    citri_init_buffer(citri);
    citri_init_compute(citri);
    citri_init_weights(citri);
    citri_init_vocab(citri);
    citri_init_vision(citri);
}
