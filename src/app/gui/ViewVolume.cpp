// Keeping a splat model's view inside its dataset's viewing volume
// (data/ViewingVolume.h): finding the volume, and the ViewportPanel members.

#include "app/gui/ViewBookmarks.h"
#include "app/gui/ViewportPanel.h"
#include "checkpoint/SplatPly.h"
#include "data/Json.h"

#include <filesystem>

namespace fs = std::filesystem;
using spirula::Sim3;

namespace gui {

void bind_file_volume(ViewportPanel& panel, const std::string& asked,
                      const std::string& file, const Sim3& file_to_model) {
    // A file that records the volume carries it wherever it goes.
    if (spirula::SplatViewHints hints; spirula::splat_ply_hints(file, hints) && !hints.balls.empty()) {
        std::vector<dsparse::ViewBall> balls;
        for (size_t i = 0; i + 3 < hints.balls.size(); i += 4)
            balls.push_back({{hints.balls[i], hints.balls[i + 1], hints.balls[i + 2]}, hints.balls[i + 3]});
        panel.set_viewing_volume(std::move(balls), file_to_model.inverse());
        return;
    }
    const FileHome h = file_home(asked, file);
    std::error_code ec;
    fs::path path;
    // The run names its dataset's file; a run from before that, the folder.
    if (!h.run_dir.empty() && fs::is_regular_file(fs::u8path(h.run_dir) / "run.json", ec)) {
        try {
            const JsonValue run = json_parse_file((fs::u8path(h.run_dir) / "run.json").string());
            const JsonValue* named = run.is_object() ? run.find("bubbles") : nullptr;
            if (named && fs::is_regular_file(fs::u8path(named->as_string()), ec))
                path = fs::u8path(named->as_string());
        } catch (const std::exception&) {
        }
    }
    if (path.empty() && !h.run_dir.empty() && !h.folder.empty())
        path = fs::u8path(h.folder) / "bubbles.ply";
    std::vector<dsparse::ViewBall> balls;
    if (!path.empty() && fs::is_regular_file(path, ec))
        balls = dsparse::read_viewing_volume(path);
    panel.set_viewing_volume(std::move(balls), h.file_to_dataset * file_to_model.inverse());
}

void ViewportPanel::set_viewing_volume(std::vector<dsparse::ViewBall> balls,
                                       const Sim3& model_to_volume) {
    _volume = std::move(balls);
    _volume_m2v = model_to_volume;
    _volume_from_ok = false;
    adopt_volume_center();
    keep_in_volume();
}

void ViewportPanel::keep_in_volume() {
    // An orthographic eye stands back by design; it is not a viewpoint.
    if (!_stay_inside || _volume.empty() || _ortho || _mode == Mode::Preview) return;
    const Sim3 to_volume = _volume_m2v * Sim3::from_3x4(_m2s).inverse();
    const double eye[3] = {_cam.pos[0], _cam.pos[1], _cam.pos[2]};
    double p[3];
    to_volume.apply(eye, p);
    const bool moved_back = dsparse::keep_in_volume(_volume, p, _volume_from_ok ? _volume_from : nullptr);
    for (int k = 0; k < 3; k++) _volume_from[k] = p[k];
    _volume_from_ok = true;
    if (!moved_back) return;
    double moved[3];
    to_volume.inverse().apply(p, moved);
    const float pos[3] = {(float)moved[0], (float)moved[1], (float)moved[2]};
    if (_cam.mode == NavCamera::Turntable || _cam.mode == NavCamera::Trackball) {
        // Still facing what it orbits, with the roll it had.
        float up[3];
        _cam.axis_up(up);
        const float tgt[3] = {_cam.target[0], _cam.target[1], _cam.target[2]};
        _cam.look_at(pos, tgt, up);
    } else {
        for (int k = 0; k < 3; k++) {
            _cam.target[k] += pos[k] - _cam.pos[k];
            _cam.pos[k] = pos[k];
        }
    }
    // A glide carries on along the boundary rather than taking this for a hand on the camera.
    if (_glide) _glide_last = _cam;
    _dirty = true;
}

}  // namespace gui
