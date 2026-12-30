/* Optional C++17 RAII convenience layer; core remains C11. */
#ifndef CHROMA_CRUSHER_HPP
#define CHROMA_CRUSHER_HPP
#include "ChromaCrusher.h"
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
namespace cc {
using RGB=cc_rgb8;
using RGBA=cc_rgba8;
using Match=cc_match;
using Options=cc_options;
using PaletteOptions=cc_palette_options;
using Palette=std::vector<RGB>;
inline void check(cc_status s) {
    if (s!=CC_OK) throw std::runtime_error("ChromaCrusher status " + std::to_string(static_cast<int>(s)));
}
class Quantizer {
    cc_plan plan_{};
public:
    explicit Quantizer(const Palette& palette,Options options=cc_default_options()) {
        check(cc_plan_init(&plan_,palette.data(),palette.size(),&options));
    }
    Match match(RGB c) const { Match m{};check(cc_quantize(&plan_,c,&m));return m; }
    std::vector<uint8_t> quantize(const std::vector<RGB>& in) const {
        std::vector<uint8_t> out(in.size());
        check(cc_quantize_batch(&plan_,in.data(),in.size(),out.data(),out.size()));return out;
    }
    const cc_plan& plan() const noexcept{return plan_;}
};
class Trainer {
    std::unique_ptr<cc_palette_workspace> workspace_{new cc_palette_workspace};
public:
    Palette train(const std::vector<RGB>& input,size_t count,PaletteOptions opts=cc_default_palette_options(),
                  const std::vector<float>& weights={}) {
        if (!weights.empty() && weights.size()!=input.size())throw std::invalid_argument("weight count mismatch");
        if(count==0||count>CC_MAX_COLORS)throw std::invalid_argument("palette count");
        Palette out(count);cc_palette_stats stats{};
        check(cc_palette_build(workspace_.get(),input.data(),input.size(),weights.empty()?nullptr:weights.data(),
                               count,&opts,out.data(),out.size(),&stats));
        out.resize(stats.count);return out;
    }
};
}
#endif
