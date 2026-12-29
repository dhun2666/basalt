// tests/core/model_file_base_pack_test.cpp - meta.base_pack / base_sections inheritance on synthetic .basalt packs:
// a delta pack inherits sections it does not hold from a base pack, validates declared bytes and header sha256, lets
// its own sections win, resolves the TP2 expert source to the base pack's experts part, and the inherited GGUF view
// reads tensors from a shared section in another base-pack part. No model, no GPU.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/platform/file.hpp"
#include "models/mistral5/expert_source.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;
using basalt::models::mistral5::ExpertSource;
using basalt::models::mistral5::expert_source_path;
using basalt::models::mistral5::open_expert_source;
using basalt::models::mistral5::set_tp_expert_source;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// SHA-256 of a section's bytes, for the header table and the delta meta's base_sections declaration.
std::array<uint8_t, 32> sha256_digest(const std::string& data) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
        0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
        0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
        0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
        0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::string m = data;
    m += (char) 0x80;
    while (m.size() % 64 != 56) m += (char) 0;
    const uint64_t bits = (uint64_t) data.size() * 8;
    for (int i = 7; i >= 0; --i) m += (char) ((bits >> (8 * i)) & 0xff);
    const auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    for (size_t off = 0; off < m.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t) (unsigned char) m[off + 4 * i] << 24) | ((uint32_t) (unsigned char) m[off + 4 * i + 1] << 16) |
                   ((uint32_t) (unsigned char) m[off + 4 * i + 2] << 8) | (uint32_t) (unsigned char) m[off + 4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t v[8];
        std::copy(h, h + 8, v);
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
            const uint32_t t1 = v[7] + s1 + ((v[4] & v[5]) ^ (~v[4] & v[6])) + K[i] + w[i];
            const uint32_t s0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
            const uint32_t t2 = s0 + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            std::copy_backward(v, v + 7, v + 8);
            v[4] += t1;
            v[0] = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) h[i] += v[i];
    }
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 4; ++j) out[(size_t) (i * 4 + j)] = (uint8_t) (h[i] >> (24 - 8 * j));
    return out;
}

std::string hex_digest(const std::array<uint8_t, 32>& digest) {
    static const char* kHex = "0123456789abcdef";
    std::string out;
    for (uint8_t b : digest) { out += kHex[b >> 4]; out += kHex[b & 15]; }
    return out;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("basalt-base-pack-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

struct Sec {
    std::string name;
    std::string data;
};

/// Writes a one-file model with the given sections, each at a multiple of kSectionAlign.
std::string write_model(const fs::path& path, const std::vector<Sec>& secs) {
    std::vector<char> file((size_t) kHeaderBytes, 0);
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, 8);
    h.version = kModelVersion;
    h.n_sections = (uint32_t) secs.size();
    for (size_t i = 0; i < secs.size(); ++i) {
        const uint64_t off = (file.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
        file.resize((size_t) off, 0);
        file.insert(file.end(), secs[i].data.begin(), secs[i].data.end());
        SectionEntry e{};
        std::memcpy(e.name, secs[i].name.data(), secs[i].name.size());
        e.offset = off;
        e.bytes = secs[i].data.size();
        const std::array<uint8_t, 32> digest = sha256_digest(secs[i].data);
        std::memcpy(e.sha256, digest.data(), digest.size());
        std::memcpy(file.data() + sizeof h + i * sizeof e, &e, sizeof e);
    }
    h.file_bytes = file.size();
    std::memcpy(file.data(), &h, sizeof h);
    std::ofstream(path, std::ios::binary).write(file.data(), (std::streamsize) file.size());
    return path.string();
}

struct PartSec {
    std::string name;
    std::string data;
    uint8_t part;
};

/// Writes a pack of `n_parts` parts, NAME-01.basalt ...: part 1 carries the whole table, a later part its sections.
void write_parts(const fs::path& first, const std::vector<PartSec>& secs, unsigned n_parts, uint8_t id) {
    const std::string stem = first.string().substr(0, first.string().size() - 10);
    std::vector<std::vector<char>> files(n_parts, std::vector<char>((size_t) kHeaderBytes, 0));
    std::vector<SectionEntry> entries;
    for (const PartSec& ps : secs) {
        std::vector<char>& f = files[ps.part];
        const uint64_t off = (f.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
        f.resize((size_t) off, 0);
        f.insert(f.end(), ps.data.begin(), ps.data.end());
        SectionEntry e{};
        std::memcpy(e.name, ps.name.data(), ps.name.size());
        e.offset = off;
        e.bytes = ps.data.size();
        e.part = ps.part;
        const std::array<uint8_t, 32> digest = sha256_digest(ps.data);
        std::memcpy(e.sha256, digest.data(), digest.size());
        entries.push_back(e);
    }
    for (unsigned k = 0; k < n_parts; ++k) {
        FileHeader h{};
        std::memcpy(h.magic, kModelMagic, 8);
        h.version = kModelVersion;
        h.part = (uint8_t) k;
        h.extra_parts = (uint8_t) (n_parts - 1);
        std::memset(h.pack_id, id, sizeof h.pack_id);
        h.file_bytes = files[k].size();
        std::vector<SectionEntry> own;
        for (const SectionEntry& e : entries)
            if (k == 0 || e.part == k) own.push_back(e);
        h.n_sections = (uint32_t) own.size();
        std::memcpy(files[k].data(), &h, sizeof h);
        for (size_t i = 0; i < own.size(); ++i)
            std::memcpy(files[k].data() + sizeof h + i * sizeof(SectionEntry), &own[i], sizeof(SectionEntry));
        if (k == 0)
            for (unsigned j = 1; j < n_parts; ++j) {
                PartEntry pe{};
                pe.bytes = files[j].size();
                std::memset(pe.pack_id, id, sizeof pe.pack_id);
                std::memcpy(files[0].data() + sizeof h + own.size() * sizeof(SectionEntry) + (j - 1) * sizeof pe, &pe,
                            sizeof pe);
            }
        const std::string path = k == 0 ? first.string() : stem + (k < 9 ? "-0" : "-") + std::to_string(k + 1) + ".basalt";
        std::ofstream(path, std::ios::binary).write(files[k].data(), (std::streamsize) files[k].size());
    }
}

std::string delta_meta(const std::string& base_pack, const std::vector<std::pair<std::string, uint64_t>>& declared,
                       bool with_tensors, const std::map<std::string, std::string>& hashes = {}) {
    std::string m = R"({"format":"basalt","base_pack":")" + base_pack + R"(","base_sections":{)";
    for (size_t i = 0; i < declared.size(); ++i) {
        if (i) m += ",";
        m += R"(")" + declared[i].first + R"(":{"bytes":)" + std::to_string(declared[i].second);
        if (const auto it = hashes.find(declared[i].first); it != hashes.end())
            m += R"(,"sha256":")" + it->second + R"(")";
        m += "}";
    }
    m += "}";
    if (with_tensors) {
        m += R"(,"gguf_kv":{"general.architecture":"test"},)"
             R"("tensors":{)"
             R"("a.weight":{"type_id":0,"shape":[25],"offset":0},)"
             R"("b.weight":{"type_id":0,"shape":[10],"offset":16,"section":"aux","bytes":40}}})";
    } else {
        m += "}";
    }
    return m;
}
}  // namespace

int main() {
    TempDir d;
    const fs::path pd = d.path / "packs";
    fs::create_directories(pd);

    std::string gg(2 * kTensorAlign, '\0');
    for (size_t i = 0; i < 100; ++i) gg[i] = (char) (i + 1);
    for (size_t i = 0; i < 40; ++i) gg[kTensorAlign + i] = (char) (200 + i);
    std::string aux(1024, '\0');
    for (size_t i = 0; i < aux.size(); ++i) aux[i] = (char) (i * 13 + 5);
    const std::string exp(3 * 4096 + 7, 'q');
    const std::string exp_sha = hex_digest(sha256_digest(exp));
    const std::string base_meta = R"({"format":"basalt","base_only":"yes"})";

    const std::string base1 = (pd / "B-01.basalt").string(), base2 = (pd / "B-02.basalt").string();
    write_parts(pd / "B-01.basalt",
                {{"meta", base_meta, 0}, {"gguf", gg, 0}, {"experts", exp, 1}, {"aux", aux, 1}}, 2, 42);
    check(fs::exists(base1) && fs::exists(base2), "wrote a two-part base pack");

    std::string err;
    std::printf("1. delta pack inherits sections from a multi-part base pack\n");
    {
        const std::string delta = write_model(pd / "D-01.basalt",
                                              {{"meta", delta_meta("B-01.basalt",
                                                                   {{"gguf", gg.size()}, {"experts", exp.size()}, {"aux", aux.size()}},
                                                                   true)}});
        ModelFile m;
        check(m.open(delta, err), "open delta pack: " + err);
        check(m.find("meta") != nullptr && m.find("meta")->path == delta, "the delta's own meta section stays its own");
        check(m.find("gguf") != nullptr && m.find("gguf")->path == base1, "gguf is inherited from base part 1");
        check(m.find("experts") != nullptr && m.find("experts")->path == base2, "experts is inherited from base part 2");
        check(m.find("aux") != nullptr && m.find("aux")->path == base2, "aux is inherited from base part 2");
        check(m.range("experts").offset == m.find("experts")->offset &&
                  m.range("experts").bytes == exp.size() && m.range("experts").path == base2,
              "an inherited range names the base part and offset");
        std::vector<uint8_t> raw;
        check(m.read("experts", raw, err) && raw.size() == exp.size() && raw[0] == 'q' && raw.back() == 'q',
              "an inherited section is read from the base part: " + err);
        uint64_t delta_bytes = 0, base1_bytes = 0;
        (void) basalt::platform::file_size(delta, delta_bytes);
        (void) basalt::platform::file_size(base1, base1_bytes);
        check(m.file_bytes() == delta_bytes && m.pack_bytes() == delta_bytes + gg.size() + exp.size() + aux.size(),
              "pack_bytes counts the delta file and each inherited section");

        std::printf("2. the inherited GGUF view reads a tensor in another base-pack part\n");
        check(m.register_gguf_view(err), "register_gguf_view: " + err);
        const basalt::GgufModel g(std::vector<std::string>{delta});
        check(g.meta().get("general.architecture") && g.meta().get("general.architecture")->s == "test",
              "metadata comes from the delta's meta.gguf_kv");
        const basalt::TensorInfo* a = g.find("a.weight");
        const basalt::TensorInfo* b = g.find("b.weight");
        check(a != nullptr && a->file_path.empty() && g.in_bounds(*a, 0) && g.shard(0).tensor_data(*a)[0] == 1 &&
                  g.shard(0).tensor_data(*a)[99] == 100,
              "a tensor in the gguf section is read from the base part that holds gguf");
        uint64_t base2_bytes = 0;
        (void) basalt::platform::file_size(base2, base2_bytes);
        check(b != nullptr && b->file_path == base2 && b->alt_file_size == base2_bytes && g.in_bounds(*b, 0),
              "a tensor in a shared section names that file and its size");
        check(b != nullptr && g.shard(0).tensor_data(*b)[0] == (uint8_t) aux[16] &&
                  g.shard(0).tensor_data(*b)[39] == (uint8_t) aux[55],
              "its bytes come from the shared section's mapping");
        ModelSources src;
        model_sources(m, src);
        check(src.model_path == delta && src.experts.path == base2, "model_sources keeps the delta path and experts part");
    }

    std::printf("3. base_sections validation and refusal paths\n");
    {
        const std::string bad_size = write_model(
            pd / "bad-size.basalt", {{"meta", delta_meta("B-01.basalt", {{"experts", 123}}, false)}});
        ModelFile m;
        std::string e;
        check(!m.open(bad_size, e) && e.find("base_pack section 'experts' size mismatch") != std::string::npos,
              "a released base section size mismatch is refused: " + e);
    }
    {
        const std::string meta = delta_meta("B-01.basalt", {{"experts", exp.size()}}, false, {{"experts", exp_sha}});
        const std::string ok_sha = write_model(pd / "ok-sha.basalt", {{"meta", meta}});
        ModelFile m;
        std::string e;
        check(m.open(ok_sha, e), "a matching base section sha256 is accepted: " + e);
    }
    {
        const std::string meta =
            delta_meta("B-01.basalt", {{"experts", exp.size()}}, false, {{"experts", std::string(64, '0')}});
        const std::string bad_sha = write_model(pd / "bad-sha.basalt", {{"meta", meta}});
        ModelFile m;
        std::string e;
        check(!m.open(bad_sha, e) && e.find("base_pack section 'experts' sha256 mismatch") != std::string::npos,
              "a base section header sha256 mismatch is refused: " + e);
    }
    {
        const std::string missing = write_model(
            pd / "missing.basalt", {{"meta", delta_meta("nope.basalt", {}, false)}});
        ModelFile m;
        std::string e;
        check(!m.open(missing, e) && e.find("base_pack (") != std::string::npos && e.find("nope.basalt") != std::string::npos,
              "a missing base pack is named: " + e);
    }
    {
        const std::string late = write_model(
            pd / "late.basalt", {{"meta", delta_meta("B-02.basalt", {}, false)}});
        ModelFile m;
        std::string e;
        check(!m.open(late, e) && e.find("base_pack (") != std::string::npos && e.find("not part 1") != std::string::npos,
              "a base pack part other than part 1 is refused: " + e);
    }

    std::printf("4. a delta section wins over the base section of the same name\n");
    {
        const std::string mine = "mine";
        const std::string delta = write_model(
            pd / "override.basalt",
            {{"meta", delta_meta("B-01.basalt", {{"gguf", gg.size()}, {"experts", exp.size()}, {"aux", aux.size()}}, true)},
             {"experts", mine}});
        ModelFile m;
        std::string e;
        check(m.open(delta, e), "open delta with its own experts: " + e);
        check(m.find("experts") != nullptr && m.find("experts")->path == delta && m.range("experts").bytes == mine.size() &&
                  m.range("gguf").path == base1 && m.range("aux").path == base2,
              "the delta's experts hides the base's, other sections still inherit");
        uint64_t delta_bytes = 0;
        (void) basalt::platform::file_size(delta, delta_bytes);
        check(m.pack_bytes() == delta_bytes + gg.size() + aux.size(),
              "pack_bytes counts the delta's own experts, not the hidden base section");
        std::vector<uint8_t> raw;
        check(m.read("experts", raw, e) && std::string(raw.begin(), raw.end()) == mine,
              "the hidden base experts is not read: " + e);
    }

    std::printf("5. TP2 expert config source resolves experts_fd_ and experts_range.path from an inherited base_pack\n");
    {
        const std::string meta = delta_meta("B-01.basalt", {{"experts", exp.size()}, {"aux", aux.size()}}, false,
                                            {{"experts", exp_sha}});
        const std::string delta = write_model(pd / "tp2-delta.basalt", {{"meta", meta}});
        ModelFile m;
        std::string e;
        check(m.open(delta, e), "open delta pack for the TP2 expert source: " + e);
        const FileRange range = m.range("experts");
        check(range.path == base2, "experts_range.path names the base pack part holding experts");
        const int dense_fd = basalt::platform::open_fd_utf8(delta);
        check(dense_fd >= 0, "open the delta's dense descriptor");
        ExpertSource src;
        const bool resolved = open_expert_source(range, delta, dense_fd, src, e);
        check(resolved, "TP2 expert source resolves: " + e);
        check(src.path == base2 && expert_source_path(range, delta) == base2,
              "TP2 expert path is the base pack part, not the delta path");
        check(src.fd >= 0 && src.fd != dense_fd && src.owns_fd,
              "TP2 experts_fd_ is a descriptor opened on the base part, not the delta fd_");
        struct TpConfigProbe {
            int fd = -1;
            std::string path;
        } cfg;
        set_tp_expert_source(cfg, range, delta, src.fd);
        check(cfg.fd == src.fd && cfg.fd >= 0 && cfg.fd != dense_fd && cfg.path == base2,
              "TP2 Config receives experts_fd_ and experts_range.path, not the delta fd_ / path");
        std::vector<uint8_t> got(exp.size());
        check(src.fd >= 0 && basalt::platform::pread_all(src.fd, got.data(), got.size(), range.offset) &&
                  std::string(got.begin(), got.end()) == exp,
              "TP2 experts_fd_ reads the inherited experts bytes at experts_range.offset");
        if (src.owns_fd && src.fd >= 0) basalt::platform::close_fd(src.fd);
        if (dense_fd >= 0) basalt::platform::close_fd(dense_fd);

        const std::string own_delta = write_model(
            pd / "tp2-own.basalt",
            {{"meta", delta_meta("B-01.basalt", {}, false)}, {"experts", "mine"}});
        ModelFile own;
        std::string oe;
        check(own.open(own_delta, oe), "open delta with its own experts for the TP2 source: " + oe);
        const int own_fd = basalt::platform::open_fd_utf8(own_delta);
        check(own_fd >= 0, "open the delta's own descriptor");
        ExpertSource same;
        check(open_expert_source(own.range("experts"), own_delta, own_fd, same, oe),
              "TP2 same-file expert source resolves: " + oe);
        check(same.path == own_delta && same.fd == own_fd && !same.owns_fd,
              "a delta-held experts section reuses the delta path and fd_");
        set_tp_expert_source(cfg, own.range("experts"), own_delta, same.fd);
        check(cfg.fd == own_fd && cfg.path == own_delta,
              "TP2 Config keeps the delta path and fd_ when the delta holds experts itself");
        if (own_fd >= 0) basalt::platform::close_fd(own_fd);
    }

    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
