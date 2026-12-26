// Offline parity check for LocalMimicAdapter future-window goals.
//
// Replays a synthetic pelvis/joint trajectory through LocalMimicAdapter and compares
// every emitted goal against the training-side fixture written by
// humanoid-trampoline/scripts/export_r1_supermimic_deploy_bundle.py.
//
// Usage (paths relative to $WORKSPACE):
//   mimic_window_check <model_config.yaml> <bundle_dir> <frames> <stride> <clip> [<clip>...]
#include <cmath>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "legged_rl_deploy/motion/cnpy.h"
#include "legged_rl_deploy/motion/local_mimic_adapter.h"
#include <legged_base/LeggedModel.h>
#include <legged_base/LeggedState.h>
#include <legged_base/Utils.h>

using legged_rl_deploy::LocalMimicAdapter;

int main(int argc, char** argv) {
  std::string anchor = "auto";
  int argi = 1;
  if (argc >= 3 && std::string(argv[1]) == "--anchor") {
    anchor = argv[2];
    argi = 3;
  }
  if (argc - argi < 5) {
    std::cerr << "usage: " << argv[0]
              << " [--anchor auto|pelvis|torso] <model_config.yaml> <bundle_dir> <frames> <stride> <clip>...\n";
    return 2;
  }
  const std::string ws = legged_base::getEnv("WORKSPACE") + "/";
  LeggedModel model;
  model.loadConfig(YAML::LoadFile(ws + argv[argi]));
  const std::string bundle = ws + argv[argi + 1];
  const size_t frames = std::stoul(argv[argi + 2]);
  const size_t stride = std::stoul(argv[argi + 3]);
  const size_t nj = model.nJoints();
  std::vector<size_t> ids(nj);
  std::iota(ids.begin(), ids.end(), 0);

  cnpy::npz_t fixture = cnpy::npz_load(bundle + "/parity/mimic_window_fixture.npz");
  double worst = 0.0;
  for (int c = argi + 4; c < argc; ++c) {
    const std::string clip = argv[c];
    auto& quat = fixture[clip + "__robot_quat_wxyz"];
    auto& qpos = fixture[clip + "__robot_joint_pos"];
    auto& goal = fixture[clip + "__expected_goal"];
    const size_t steps = quat.shape[0];
    const size_t dim = goal.shape[1];

    LocalMimicAdapter::Config cfg;
    cfg.file = bundle + "/motions/" + clip + ".npz";
    cfg.fps = 50.0f;
    cfg.hardware_order = false;
    cfg.anchor = anchor;
    cfg.window_frames = frames;
    cfg.window_stride = stride;
    LocalMimicAdapter adapter(cfg, model, ids, dim);

    LeggedState state(static_cast<int>(nj), model.jointOrder());
    double clip_worst = 0.0;
    std::vector<float> out;
    for (size_t k = 0; k < steps; ++k) {
      const float* q = quat.data<float>() + 4 * k;
      state.setBaseRotationFromQuaternion(Eigen::Quaterniond(q[0], q[1], q[2], q[3]));
      Eigen::VectorXd jp(nj);
      for (size_t j = 0; j < nj; ++j) jp[j] = qpos.data<float>()[nj * k + j];
      state.setJointPos(jp);
      if (k == 0) {
        adapter.reset(state, 0.02f);
      } else {
        adapter.step(state);
      }
      adapter.read(out);
      for (size_t i = 0; i < dim; ++i) {
        clip_worst = std::max(
            clip_worst, std::abs(static_cast<double>(out[i]) - goal.data<float>()[dim * k + i]));
      }
    }
    std::cout << clip << ": steps=" << steps << " dim=" << dim
              << " max_abs_err=" << clip_worst << std::endl;
    worst = std::max(worst, clip_worst);
  }
  std::cout << "WORST max_abs_err=" << worst << std::endl;
  return worst < 1e-4 ? 0 : 1;
}
