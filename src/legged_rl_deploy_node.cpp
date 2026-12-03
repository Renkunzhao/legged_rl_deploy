
#include <yaml-cpp/yaml.h>
#include <rclcpp/rclcpp.hpp>

#include "legged_rl_deploy/legged_rl_deploy.h"
#include <logger/CsvLogger.h>
#include <unitree_lowlevel/csv_log_path.hpp>

int main(int argc, char* argv[]) {
  rclcpp::init(argc, argv);

  if (argc < 3) {
    std::cout << "Usage: " << argv[0] << " networkInterface configFile\n";
    rclcpp::shutdown();
    return -1;
  }

  std::cout << "WARNING: Make sure the robot is hung up or lying on the ground.\n"
            << "Press Enter to continue..." << std::endl;
  std::cin.ignore();

  const std::string configFile = argv[2];
  std::cout << "[go2_test] Load config from " << configFile << std::endl;

  YAML::Node configNode = YAML::LoadFile(configFile);
  auto llc_config_file = legged_base::getEnv("WORKSPACE") + "/" + configNode["llc_config_file"].as<std::string>();
  auto llc_config_node = YAML::LoadFile(llc_config_file);

  std::string log_path;
  // One file per run (data_<YYYYMMDD_HHMMSS>_<config stem>.csv) instead of a fixed data.csv that every
  // launch overwrote; see unitree_lowlevel/csv_log_path.hpp.
  log_path = unitree_lowlevel::makeRunCsvPath(
      legged_base::getEnv("WORKSPACE") + "/" + llc_config_node["log_path"].as<std::string>(), configFile);
  std::cout << "[CsvLogger] this run will be saved to " << log_path << " (written when the node exits)"
            << std::endl;

  CsvLogger& csvLogger = CsvLogger::getInstance();
  csvLogger.setCsvPath(log_path);
  csvLogger.init();

  auto go2_node = std::make_shared<legged_rl_deploy::LeggedRLDeploy>(configFile);

  rclcpp::executors::MultiThreadedExecutor exec;
  exec.add_node(go2_node);

  go2_node->start(llc_config_file);

  exec.spin();

  exec.remove_node(go2_node);
  go2_node.reset();
  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  // Never overwrite an existing file (two runs started in the same second with the same config).
  log_path = unitree_lowlevel::uniqueCsvPath(log_path);
  csvLogger.setCsvPath(log_path);
  csvLogger.save();
  unitree_lowlevel::updateLatestCsvLink(log_path);
  return 0;
}
