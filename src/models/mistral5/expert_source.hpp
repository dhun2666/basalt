// src/models/mistral5/expert_source.hpp - the file and descriptor a loader reads a pack's routed-experts section from.
//
// A delta pack (meta.base_pack / base_sections) inherits sections it lacks from a base pack.  When the inherited
// section is `experts`, pack_.experts_range names the base pack part that holds it (path, offset, bytes) while dense
// tensors stay in the delta's own file.  Both expert loaders -- the single-GPU/peer ExpertTierSpec (model.cpp) and
// TP2 TpExpertStore::Config (model_tp2.cpp + tp_experts.cpp) -- must read routed experts through the experts file's
// descriptor (experts_fd_) and path, never the delta's dense fd_ / req.paths.front().
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/platform/file.hpp"

#include <string>

namespace basalt::models::mistral5 {

/// The file that holds a pack's routed-experts section: `experts_range.path` when the section is inherited from a
/// base pack part, else the model's own path.
inline std::string expert_source_path(const core::FileRange& experts_range, const std::string& model_path) {
    return experts_range.path.empty() ? model_path : experts_range.path;
}

/// The resolved routed-experts source: `path` is the file that holds the `experts` section and `fd` is a descriptor
/// open on it.  When the section lives in another file than the model (an inherited base_pack section), `fd` is a
/// new descriptor on that file (`owns_fd` says the caller closes it); otherwise `fd` reuses the model's descriptor.
struct ExpertSource {
    int fd = -1;               ///< descriptor of `path`
    std::string path;          ///< the file that holds the `experts` section
    bool owns_fd = false;      ///< true when `fd` is separately opened and must be closed by the caller
};

/// Fills a TP2 expert store config's source fields (`TpExpertStore::Config::fd` and `::path`): the descriptor
/// `experts_fd_` opened on the experts file and `expert_source_path(experts_range, model_path)`, never the delta's
/// dense fd_ / path when the experts section is inherited from a base pack.
template <class Config>
inline void set_tp_expert_source(Config& cfg, const core::FileRange& experts_range, const std::string& model_path,
                                 int experts_fd) {
    cfg.fd = experts_fd;
    cfg.path = expert_source_path(experts_range, model_path);
}

/// Resolves the routed-experts file and opens its descriptor when it is not the model file itself.  False with
/// `err` ("cannot open ...") when the experts file cannot be opened.
inline bool open_expert_source(const core::FileRange& experts_range, const std::string& model_path, int model_fd,
                               ExpertSource& out, std::string& err) {
    out = {};
    out.path = expert_source_path(experts_range, model_path);
    if (out.path == model_path) {
        out.fd = model_fd;
        if (model_fd < 0) { err = "cannot open " + out.path; return false; }
        return true;
    }
    out.fd = platform::open_fd_utf8(out.path);
    if (out.fd < 0) {
        err = "cannot open " + out.path;
        return false;
    }
    out.owns_fd = true;
    return true;
}

}  // namespace basalt::models::mistral5
