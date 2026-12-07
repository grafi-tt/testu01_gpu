// SPDX-License-Identifier: Apache-2.0
//
// The text of the instances of the tests: a line of the name of a test and its parameters as key=value (to_string),
// and back (parse_test, parse_tests). The parameters of every struct of testu01_gpu_tests.hpp are listed once, by their
// keys, members and notations, for both.
#include <bit>
#include <charconv>
#include <cmath>
#include <format>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "testu01_gpu.hpp"

namespace testu01_gpu {

namespace {

// the notation of a value: a number, 2^v (the members lg_x of x = 2^lg_x), 2^-v, or a bool as 0 or 1
enum class Form { kNumber, kPow2, kInvPow2, kBool };

// a parameter of an instance of T: its key (that of TestU01), its member and its notation; an optional one may be
// left out of a line (its default is that of T)
template <class T>
struct Field {
    std::string_view key;
    std::variant<int T::*, long long T::*, bool T::*> member;
    Form form = Form::kNumber;
    bool optional = false;
};

template <class T>
struct Tag {};

// the parameters of T in their order in a line
#define TESTU01_GPU_FIELDS(Type, ...)                      \
    const std::vector<Field<Type>>& fields(Tag<Type>) {    \
        using T = Type;                                    \
        static const std::vector<Field<T>> f{__VA_ARGS__}; \
        return f;                                          \
    }

constexpr Form kPow2 = Form::kPow2, kInvPow2 = Form::kInvPow2, kBool = Form::kBool;

TESTU01_GPU_FIELDS(PokerParams, {"n", &T::n}, {"r", &T::r}, {"d", &T::d}, {"k", &T::k})
TESTU01_GPU_FIELDS(CouponParams, {"n", &T::n}, {"r", &T::r}, {"d", &T::d})
TESTU01_GPU_FIELDS(GapParams, {"n", &T::n}, {"r", &T::r}, {"beta", &T::lg_beta, kInvPow2})
TESTU01_GPU_FIELDS(MaxOftParams, {"N", &T::N}, {"n", &T::n}, {"d", &T::d}, {"t", &T::t})
TESTU01_GPU_FIELDS(CollisionOverParams, {"N", &T::N}, {"n", &T::n}, {"r", &T::r}, {"d", &T::lg_d, kPow2}, {"t", &T::t})
TESTU01_GPU_FIELDS(CollisionParams, {"N", &T::N}, {"n", &T::n}, {"r", &T::r}, {"d", &T::lg_d, kPow2}, {"t", &T::t})
TESTU01_GPU_FIELDS(BirthdaySpacingsParams, {"N", &T::N}, {"n", &T::n}, {"r", &T::r}, {"d", &T::lg_d, kPow2},
                   {"t", &T::t})
TESTU01_GPU_FIELDS(ClosePairsParams, {"N", &T::N}, {"n", &T::n}, {"t", &T::t}, {"np2s", &T::np2s, kBool, true})
TESTU01_GPU_FIELDS(ClosePairsBitMatchParams, {"N", &T::N}, {"n", &T::n}, {"r", &T::r}, {"k", &T::k})
TESTU01_GPU_FIELDS(PermutationParams, {"n", &T::n}, {"r", &T::r}, {"t", &T::t})
TESTU01_GPU_FIELDS(RunParams, {"N", &T::N}, {"n", &T::n}, {"r", &T::r}, {"up", &T::up, kBool})
TESTU01_GPU_FIELDS(SerialOverParams, {"n", &T::n}, {"r", &T::r}, {"d", &T::lg_d, kPow2}, {"t", &T::t})
TESTU01_GPU_FIELDS(CollisionPermutParams, {"N", &T::N}, {"n", &T::n}, {"r", &T::r}, {"t", &T::t})
TESTU01_GPU_FIELDS(WeightDistribParams, {"n", &T::n}, {"r", &T::r}, {"k", &T::k}, {"beta", &T::lg_beta, kInvPow2})
TESTU01_GPU_FIELDS(Savir2Params, {"N", &T::N}, {"n", &T::n}, {"r", &T::r}, {"m", &T::lg_m, kPow2}, {"t", &T::t})
TESTU01_GPU_FIELDS(GcdParams, {"N", &T::N}, {"n", &T::n}, {"r", &T::r}, {"s", &T::s})
TESTU01_GPU_FIELDS(HammingWeight2Params, {"N", &T::N}, {"n", &T::n}, {"r", &T::r}, {"s", &T::s}, {"L", &T::L})
TESTU01_GPU_FIELDS(HammingCorrParams, {"n", &T::n}, {"r", &T::r}, {"s", &T::s}, {"L", &T::L})
TESTU01_GPU_FIELDS(HammingIndepParams, {"N", &T::N}, {"n", &T::n}, {"r", &T::r}, {"s", &T::s}, {"L", &T::L})
TESTU01_GPU_FIELDS(BitRunParams, {"n", &T::n}, {"r", &T::r}, {"s", &T::s})
TESTU01_GPU_FIELDS(LongestHeadRunParams, {"n", &T::n}, {"r", &T::r}, {"s", &T::s}, {"L", &T::L})
TESTU01_GPU_FIELDS(AutoCorParams, {"N", &T::N}, {"n", &T::n}, {"r", &T::r}, {"s", &T::s}, {"d", &T::d})
TESTU01_GPU_FIELDS(SampleCorrParams, {"n", &T::n}, {"k", &T::k})
TESTU01_GPU_FIELDS(SampleProdParams, {"N", &T::N}, {"n", &T::n}, {"t", &T::t})
TESTU01_GPU_FIELDS(SampleMeanParams, {"N", &T::N}, {"n", &T::n}, {"r", &T::r})
TESTU01_GPU_FIELDS(RandomWalk1Params, {"n", &T::n}, {"r", &T::r}, {"s", &T::s}, {"L", &T::L})
TESTU01_GPU_FIELDS(PeriodsInStringsParams, {"N", &T::N}, {"n", &T::n}, {"r", &T::r}, {"s", &T::s})
TESTU01_GPU_FIELDS(SumCollectorParams, {"n", &T::n}, {"r", &T::r}, {"g", &T::g})
TESTU01_GPU_FIELDS(Fourier3Params, {"N", &T::N}, {"n", &T::lg_n, kPow2}, {"r", &T::r}, {"s", &T::s})
TESTU01_GPU_FIELDS(LinearCompParams, {"n", &T::n}, {"r", &T::r}, {"s", &T::s})
TESTU01_GPU_FIELDS(MatrixRankParams, {"N", &T::N}, {"n", &T::n}, {"r", &T::r}, {"s", &T::s}, {"L", &T::L}, {"k", &T::k})
TESTU01_GPU_FIELDS(AppearanceSpacingsParams, {"Q", &T::Q}, {"K", &T::K}, {"r", &T::r}, {"s", &T::s}, {"L", &T::L})
TESTU01_GPU_FIELDS(LempelZivParams, {"N", &T::N}, {"n", &T::lg_n, kPow2}, {"r", &T::r}, {"s", &T::s})

#undef TESTU01_GPU_FIELDS

[[noreturn]] void fail(std::string_view what) {
    throw std::invalid_argument(std::format("testu01_gpu: {}", what));
}

// a whole integer, also in the notation of a double of an integral value (e.g. 1e9)
std::optional<long long> number(std::string_view s) {
    long long v;
    if (auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
        ec == std::errc() && end == s.data() + s.size())
        return v;
    double d;
    if (auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), d);
        ec == std::errc() && end == s.data() + s.size() && std::isfinite(d) && d == std::trunc(d) &&
        std::fabs(d) < 0x1p63)
        return static_cast<long long>(d);
    return std::nullopt;
}

// the value of a parameter in its notation
long long value(std::string_view name, std::string_view key, std::string_view s, Form form) {
    const auto bad = [&]() -> long long {
        const char* forms[] = {"an integer or 2^k", "2^k or a power of 2", "2^-k", "0 or 1"};
        fail(std::format("{}: {}={} is not {}", name, key, s, forms[static_cast<int>(form)]));
    };
    switch (form) {
        case Form::kNumber:
            if (s.starts_with("2^")) {
                if (const auto v = number(s.substr(2)); v && *v >= 0 && *v < 63) return 1LL << *v;
            } else if (const auto v = number(s)) {
                return *v;
            }
            return bad();
        case Form::kBool:
            if (s == "0" || s == "1") return s == "1";
            return bad();
        case Form::kPow2:
            if (s.starts_with("2^")) {
                if (const auto v = number(s.substr(2)); v && *v >= 0 && *v < 64) return *v;
            } else if (const auto v = number(s);
                       v && *v > 0 && std::has_single_bit(static_cast<unsigned long long>(*v))) {
                return std::countr_zero(static_cast<unsigned long long>(*v));
            }
            return bad();
        case Form::kInvPow2:
            if (s.starts_with("2^-"))
                if (const auto v = number(s.substr(3)); v && *v >= 0 && *v < 64) return *v;
            return bad();
    }
    return bad();
}

template <class T>
std::string params_of(const T& p) {
    std::string r;
    for (const Field<T>& f : fields(Tag<T>{})) {
        const long long v = std::visit([&](auto m) { return static_cast<long long>(p.*m); }, f.member);
        const char* pre = f.form == Form::kPow2 ? "2^" : f.form == Form::kInvPow2 ? "2^-" : "";
        r += std::format("{}{}={}{}", r.empty() ? "" : " ", f.key, pre, v);
    }
    return r;
}

// the instance of the test of a name, value-initialized: its parameters zero, but those of a default (np2s)
template <size_t I = 0>
std::optional<TestParams> of_name(std::string_view name) {
    if constexpr (I == std::variant_size_v<TestParams>) {
        return std::nullopt;
    } else {
        if (std::variant_alternative_t<I, TestParams>::name == name) return TestParams(std::in_place_index<I>);
        return of_name<I + 1>(name);
    }
}

// the parameters of p from the words key=value
template <class T>
void assign(T& p, const std::vector<std::string_view>& words) {
    const auto& fs = fields(Tag<T>{});
    std::vector<bool> given(fs.size());
    for (const std::string_view w : words) {
        const size_t eq = w.find('=');
        const std::string_view key = w.substr(0, eq);
        size_t i = 0;
        while (i < fs.size() && fs[i].key != key) ++i;
        if (eq == std::string_view::npos || i == fs.size()) {
            std::string keys;
            for (const Field<T>& f : fs) keys += std::format(" {}", f.key);
            fail(std::format("{}: not a parameter: {} (the parameters:{})", T::name, w, keys));
        }
        if (given[i]) fail(std::format("{}: {} given twice", T::name, key));
        given[i] = true;
        const long long v = value(T::name, key, w.substr(eq + 1), fs[i].form);
        std::visit(
            [&](auto m) {
                using V = std::remove_reference_t<decltype(p.*m)>;
                if (v < std::numeric_limits<V>::min() || v > std::numeric_limits<V>::max())
                    fail(std::format("{}: {} out of range", T::name, w));
                p.*m = static_cast<V>(v);
            },
            fs[i].member);
    }
    for (size_t i = 0; i < fs.size(); ++i)
        if (!given[i] && !fs[i].optional) fail(std::format("{}: {} not given", T::name, fs[i].key));
}

std::string_view trim(std::string_view s) {
    const auto b = s.find_first_not_of(" \t\r");
    if (b == std::string_view::npos) return {};
    return s.substr(b, s.find_last_not_of(" \t\r") - b + 1);
}

}  // namespace

std::string to_string(const TestParams& t) {
    return std::visit([](const auto& p) { return std::format("{} {}", p.name, params_of(p)); }, t);
}

TestParams parse_test(std::string_view line) {
    std::vector<std::string_view> words;
    for (size_t at = 0; at < line.size();) {
        const size_t b = line.find_first_not_of(" \t\r", at);
        if (b == std::string_view::npos) break;
        const size_t e = std::min(line.find_first_of(" \t\r", b), line.size());
        words.push_back(line.substr(b, e - b));
        at = e;
    }
    if (words.empty()) fail("an empty instance");
    std::optional<TestParams> t = of_name(words[0]);
    if (!t) fail(std::format("not a test: {} (the tests: {})", words[0], std::string_view(kAllTests)));
    words.erase(words.begin());
    std::visit([&](auto& p) { assign(p, words); }, *t);
    validate(*t);
    return *t;
}

std::vector<TestParams> parse_tests(std::string_view text) {
    std::vector<TestParams> r;
    int no = 0;
    for (size_t at = 0; at <= text.size();) {
        const size_t e = std::min(text.find('\n', at), text.size());
        const std::string_view line = trim(text.substr(at, e - at));
        at = e + 1;
        ++no;
        if (line.empty() || line.starts_with('#')) continue;
        try {
            r.push_back(parse_test(line));
        } catch (const std::invalid_argument& x) {
            throw std::invalid_argument(std::format("line {}: {}", no, x.what()));
        }
    }
    return r;
}

}  // namespace testu01_gpu
