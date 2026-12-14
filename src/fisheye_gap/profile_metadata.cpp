#include "pair_common.hpp"
#include "../fisheye_mixed_export.hpp"
#include "../fisheye_verification_error.hpp"
#include <opencv2/imgcodecs.hpp>
#include <pugixml.hpp>
#include <fstream>
#include <cctype>
#include <sstream>
#include <map>
#include <limits>
#include <set>
namespace panorama::fisheye_cli::profile_pair {
namespace {
constexpr std::string_view xmpHeader{"http://ns.adobe.com/xap/1.0/\0", 29};
constexpr std::string_view crs = "http://ns.adobe.com/camera-raw-settings/1.0/";
constexpr std::string_view tiff = "http://ns.adobe.com/tiff/1.0/";
constexpr std::string_view aux = "http://ns.adobe.com/exif/1.0/aux/";
constexpr std::string_view exif = "http://ns.adobe.com/exif/1.0/";
constexpr std::string_view stCamera = "http://ns.adobe.com/photoshop/1.0/camera-profile";
constexpr std::string_view rdf = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
using Properties = std::map<std::pair<std::string, std::string>, std::string>;
[[noreturn]] void reject(const std::string &reason) { throw GeometryNotVerified("Lens profile: " + reason); }
std::pair<std::string, std::string> expanded(pugi::xml_node context, std::string_view name,
                                             bool attribute = false) {
    const auto colon = name.find(':');
    if (colon == std::string_view::npos && attribute)
        return {"", std::string(name)};
    const std::string attributeName =
        colon == std::string_view::npos ? "xmlns" : "xmlns:" + std::string(name.substr(0, colon));
    const std::string local(name.substr(colon == std::string_view::npos ? 0 : colon + 1));
    for (auto here = context; here; here = here.parent()) {
        auto ns = here.attribute(attributeName.c_str());
        if (ns)
            return {ns.value(), local};
    }
    return {"", local};
}
bool element(pugi::xml_node node, std::string_view ns, std::string_view local) {
    const auto n = expanded(node, node.name());
    return n.first == ns && n.second == local;
}
std::string field(pugi::xml_node node, std::string_view local) {
    for (auto a : node.attributes())
        if (expanded(node, a.name(), true) == std::pair{std::string(stCamera), std::string(local)})
            return a.value();
    for (auto c : node.children())
        if (element(c, stCamera, local))
            return c.child_value();
    return {};
}
void record(Properties &values, const std::pair<std::string, std::string> &key, std::string value) {
    const auto &ns = key.first;
    if (ns != crs && ns != tiff && ns != aux && ns != exif)
        return;
    const auto p = values.find(key);
    if (p != values.end() && p->second != value)
        reject("conflicting XMP property " + key.second);
    values[key] = std::move(value);
}
Properties read_xmp(const fs::path &path) {
    std::ifstream input(path, std::ios::binary);
    if (input.get() != 255 || input.get() != 0xd8)
        reject("input is not a JPEG");
    for (;;) {
        if (input.get() != 255)
            break;
        int code = input.get();
        while (code == 255)
            code = input.get();
        if (code < 0 || code == 0xda || code == 0xd9)
            break;
        int a = input.get(), b = input.get();
        int size = 256 * a + b;
        if (a < 0 || b < 0 || size < 2)
            reject("invalid JPEG segment");
        if (code != 0xe1) {
            input.seekg(size - 2, std::ios::cur);
            if (!input)
                break;
            continue;
        }
        std::string data(size - 2, '\0');
        if (!input.read(data.data(), size - 2))
            reject("truncated APP1");
        if (!std::string_view(data).starts_with(xmpHeader))
            continue;
        pugi::xml_document doc;
        if (!doc.load_buffer(data.data() + xmpHeader.size(), data.size() - xmpHeader.size()))
            reject("invalid XMP packet");
        Properties values;
        std::vector<pugi::xml_node> todo{doc};
        while (!todo.empty()) {
            const auto node = todo.back();
            todo.pop_back();
            if (element(node, rdf, "Description") && element(node.parent(), rdf, "RDF")) {
                for (auto attr : node.attributes())
                    record(values, expanded(node, attr.name(), true), attr.value());
                for (auto c : node.children())
                    if (c.first_child().type() == pugi::node_pcdata)
                        record(values, expanded(c, c.name()), c.child_value());
            }
            for (auto c : node.children())
                if (c.type() == pugi::node_element)
                    todo.push_back(c);
        }
        return values;
    }
    reject("no standard XMP calibration/crop metadata");
}
double number(const std::string &text) {
    auto one = [](const std::string &v) {
        std::size_t n = 0;
        double x;
        try {
            x = std::stod(v, &n);
        } catch (const std::exception &) {
            reject("malformed numeric metadata");
        }
        if (n != v.size() || !std::isfinite(x))
            reject("nonfinite or malformed number");
        return x;
    };
    auto p = text.find('/');
    if (p == std::string::npos)
        return one(text);
    auto den = one(text.substr(p + 1));
    if (!den)
        reject("zero denominator");
    return one(text.substr(0, p)) / den;
}
std::vector<pugi::xml_node> rows(const pugi::xml_document &doc) {
    std::vector<pugi::xml_node> all, stack{doc};
    while (!stack.empty()) {
        auto n = stack.back();
        stack.pop_back();
        if (element(n, rdf, "li") && element(n.parent(), rdf, "Seq") &&
            element(n.parent().parent(), "http://ns.adobe.com/photoshop/1.0/", "CameraProfiles"))
            all.push_back(n);
        for (auto c : n.children())
            if (c.type() == pugi::node_element)
                stack.push_back(c);
    }
    return all;
}
std::array<Optics, 2> bind_optical_profile(const Properties &values,
                                           const std::vector<pugi::xml_node> &entries,
                                           const ProfileExposure &src, Json &evidence) {
    const auto get = [&](std::string_view ns, const char *key) -> const std::string & {
        auto i = values.find({std::string(ns), key});
        if (i == values.end())
            reject("missing XMP " + std::string(key));
        return i->second;
    };
    const auto crop = [&](const char *key) { return number(get(crs, key)); };
    const auto &profileName = get(crs, "LensProfileName");
    const auto &model = get(tiff, "Model");
    const auto &lens = get(aux, "Lens");
    const auto focal = number(get(exif, "FocalLength")), aperture = number(get(exif, "ApertureValue"));
    if (!std::ranges::any_of(entries, [&](auto n) {
            return field(n, "ProfileName") == profileName && field(n, "Model") == model &&
                   field(n, "Lens") == lens;
        }))
        reject("profile, body or lens name does not match");
    if (get(crs, "LensProfileEnable") != "0" || crop("CropAngle") != 0 || crop("CropUnit") != 0)
        reject("unsupported pre-warp or crop units");
    for (auto [key, expected] :
         std::array<std::pair<const char *, double>, 4>{{{"LensManualDistortionAmount", 0},
                                                         {"PerspectiveRotate", 0},
                                                         {"PerspectiveHorizontal", 0},
                                                         {"PerspectiveVertical", 0}}})
        if (auto it = values.find({std::string(crs), key});
            it != values.end() && number(it->second) != expected)
            reject("perspective or manual distortion already applied");
    if (auto it = values.find({std::string(crs), "PerspectiveScale"});
        it != values.end() && number(it->second) != 100.)
        reject("perspective scaling already applied");
    std::array<double, 6> coefficients{};
    double distance = std::numeric_limits<double>::infinity();
    for (auto n : entries) {
        if (field(n, "Model") != model || field(n, "Lens") != lens ||
            std::abs(number(field(n, "FocalLength")) - focal) > 1e-6)
            continue;
        for (auto f : n.children())
            if (element(f, stCamera, "FisheyeModel")) {
                const auto err = std::abs(number(field(n, "ApertureValue")) - aperture);
                std::array<double, 6> c{
                    number(field(f, "ImageXCenter")),        number(field(f, "ImageYCenter")),
                    number(field(f, "FocalLengthX")),        number(field(f, "FocalLengthY")),
                    number(field(f, "RadialDistortParam1")), number(field(f, "RadialDistortParam2"))};
                if (err == distance && c != coefficients)
                    reject("ambiguous calibration at the given aperture");
                if (err < distance) {
                    distance = err;
                    coefficients = c;
                }
            }
    }
    if (distance > .02)
        reject("no fisheye calibration at the recorded aperture");
    const auto [cx, cy, fx, fy, k1, k2] = coefficients;
    const double L = crop("CropLeft"), T = crop("CropTop"), R = crop("CropRight"), B = crop("CropBottom"),
                 W = crop("CropWidth"), H = crop("CropHeight");
    if (!(L >= 0 && L < R && R <= 1 && T >= 0 && T < B && B <= 1 && W > 0 && H > 0 && fx > 0 && fy > 0 &&
          cx > 0 && cx < 1 && cy > 0 && cy < 1))
        reject("unsupported crop or optical centre");
    if (number(get(tiff, "ImageWidth")) != src.native.width ||
        number(get(tiff, "ImageLength")) != src.native.height)
        reject("JPEG dimensions do not match its XMP record");
    const bool straight = W == src.native.width && H == src.native.height,
               turned = H == src.native.width && W == src.native.height;
    if (straight == turned)
        reject("ambiguous or rescaled exported grid");
    const double uw = W / (R - L), uh = H / (B - T), longSide = std::max(uw, uh);
    double x = (cx - L) * uw - .5, y = (cy - T) * uh - .5;
    // The exported sensor has a baked quarter-turn but can lack its sign.
    // The two centres are alternatives, not an asserted camera pose.
    std::array<Optics, 2> opts;
    if (turned)
        opts = {Optics{H - 1 - y, x, fy * longSide, fx * longSide, k1, k2},
                Optics{y, W - 1 - x, fy * longSide, fx * longSide, k1, k2}};
    else
        opts = {Optics{x, y, fx * longSide, fy * longSide, k1, k2},
                Optics{W - 1 - x, H - 1 - y, fx * longSide, fy * longSide, k1, k2}};
    for (const auto &o : opts) {
        if (o.x < 0 || o.y < 0 || o.x >= src.native.width || o.y >= src.native.height ||
            std::abs(o.fx - o.fy) > 1e-6 * o.fx)
            reject("non-square optical scales or unavailable centre");
        const auto slope = [&](double z) { return 1 + 3 * k1 * z + 5 * k2 * z * z; };
        const double max = std::numbers::pi * std::numbers::pi, at = k2 ? -3 * k1 / (10 * k2) : 0;
        if (std::min(slope(0), slope(max)) <= 0 || (at > 0 && at < max && slope(at) <= 0))
            reject("non-monotone radial mapping");
    }
    evidence = {{"original", src.original.string()},
                {"sha256", src.sha256},
                {"camera", model},
                {"lens", lens},
                {"profile_name", profileName},
                {"apex", aperture},
                {"crop", {L, T, R, B, W, H}},
                {"uncropped_estimate", {uw, uh}},
                {"layouts", {describe(opts[0]), describe(opts[1])}},
                {"preapplied_optical_correction", false}};
    return opts;
}
} // namespace
Json describe(const Optics &p) { return {p.x, p.y, p.fx, p.fy, p.k1, p.k2}; }
std::array<Photo, 2> read_profile_pair(const PairProfileRequest &req,
                                       const std::array<ProfileExposure, 2> &sources, Json &evidence) {
    // Metadata can identify a profile, never authorize opening an arbitrary path.
    std::array<Properties, 2> xmp;
    for (int i = 0; i < 2; ++i) {
        if (file_sha256(sources[i].original) != sources[i].sha256)
            throw std::runtime_error("JPEG changed during profile recovery");
        xmp[i] = read_xmp(sources[i].original);
    }
    const bool directory = fs::is_directory(req.profile);
    std::vector<fs::path> paths;
    if (!directory)
        paths.push_back(req.profile);
    else {
        for (auto &file :
             fs::recursive_directory_iterator(req.profile, fs::directory_options::skip_permission_denied)) {
            if (file.is_symlink() || !file.is_regular_file())
                continue;
            auto ext = file.path().extension().string();
            std::ranges::transform(ext, ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (ext == ".lcp")
                paths.push_back(file.path());
        }
        std::ranges::sort(paths);
    }
    std::array<Photo, 2> photos;
    fs::path chosen;
    std::string digest, reason;
    for (auto &path : paths) {
        pugi::xml_document doc;
        if (!doc.load_file(path.c_str())) {
            if (directory)
                continue;
            throw std::runtime_error("Cannot parse supplied LCP file");
        }
        auto entries = rows(doc);
        std::array<std::array<Optics, 2>, 2> layouts;
        Json receipts = Json::array();
        try {
            if (entries.empty())
                reject("no Adobe camera profile records");
            for (int i = 0; i < 2; ++i) {
                Json receipt;
                layouts[i] = bind_optical_profile(xmp[i], entries, sources[i], receipt);
                receipts.push_back(std::move(receipt));
            }
        } catch (const GeometryNotVerified &error) {
            if (!directory)
                throw;
            reason = error.what();
            continue;
        }
        auto hash = file_sha256(path);
        if (!chosen.empty() && hash != digest)
            reject("multiple matching local calibration files; supply the intended LCP");
        if (chosen.empty()) {
            chosen = path;
            digest = hash;
            evidence["photos"] = std::move(receipts);
            for (int i = 0; i < 2; ++i) {
                photos[i].source = sources[i];
                photos[i].layouts = layouts[i];
            }
        }
    }
    if (chosen.empty())
        reject("no compatible local calibration for both JPEGs" +
               (reason.empty() ? std::string{} : "; " + reason));
    evidence["local_profile"] = chosen.string();
    evidence["profile_sha256"] = digest;
    for (auto &photo : photos) {
        photo.bgr =
            cv::imread(photo.source.original.string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        if (photo.bgr.empty() || photo.bgr.cols != int(photo.source.native.width) ||
            photo.bgr.rows != int(photo.source.native.height) ||
            file_sha256(photo.source.original) != photo.source.sha256)
            throw std::runtime_error("Unexpected or changed original sensor raster");
    }
    return photos;
}
} // namespace panorama::fisheye_cli::profile_pair
