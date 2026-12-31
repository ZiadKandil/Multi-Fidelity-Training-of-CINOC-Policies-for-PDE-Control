/**
 * @brief Train the policies from C++ using the python functions in src/ 
 */

#include <filesystem>
#include <fstream>
#include <iomanip>             // To set precision
#include <iostream>
#include <string>
#include <vector>
#include <pybind11/embed.h>    // To start python inside c++
#include <pybind11/stl.h>      // To allow converting between python list and c++ vector

namespace py = pybind11;

const std::string PARAMS_DIR = "results/params";

/**
 * @brief Read the settings from a YAML file
 * @param config_file Path of the YAML file
 * @return The settings as a python dictionary
 */
py::dict load_config(const std::string& config_file){
    py::object file = py::module_::import("builtins").attr("open")(config_file);  // file = open(config_file)
    return py::module_::import("yaml").attr("safe_load")(file);                  // yaml.safe_load(file)
}

/**
 * @brief Train one policy for each experiment and seed and save the parameters
 * @param config_file Path to the YAML file
 * @param experiment Name of one experiment, all of them if empty
 */
void train(const std::string& config_file, const std::string& experiment){
    // Imports as in train.py
    py::module_ env = py::module_::import("src.envs.ks1d");
    py::module_ network = py::module_::import("src.model");
    py::module_ training = py::module_::import("src.training");

    py::dict cfg = load_config(config_file);
    std::filesystem::create_directories(PARAMS_DIR);

    py::object model = network.attr("DecentralizedControlNet")(
        py::arg("features") = py::tuple(cfg["features"]),
        py::arg("L_domain") = cfg["L_domain"],
        py::arg("n_agents") = cfg["n_agents"]
    );
    py::object dynamics = env.attr("KSDynamics")(model.attr("apply"));
    py::object optimizer = training.attr("create_optimizer")(cfg["learning_rate"]);
    py::object xi_fixed = env.attr("get_actuators")(cfg["n_agents"], cfg["L_domain"]);

    std::cout << "Creating initial states ..." << std::endl;
    py::tuple pools = training.attr("create_pools")(cfg);
    std::vector<std::string> names = {experiment};

    // If user didn't specify experiment, take all experiments in the file
    if (experiment.empty()){
        names = py::list(cfg["experiments"]).cast<std::vector<std::string>>();
    }

    const auto seeds = cfg["seeds"].cast<std::vector<int>>();

    for (const std::string& name : names){

        // settings of current experiment: use_cv, batch and coarse
        py::dict settings = cfg["experiments"][name.c_str()];

        std::ofstream times_file(PARAMS_DIR + "/" + name + "_times.txt");
        times_file << std::fixed << std::setprecision(2);                   // Decimal with 2 digits after the point

        for (int seed : seeds){

            const std::string params_file = PARAMS_DIR + "/" + name + "_seed" + std::to_string(seed) + ".msgpack";

            py::tuple result = training.attr("train_mf")(
                cfg, model, dynamics, optimizer, xi_fixed, pools[0], pools[1], 
                name, params_file, seed, **settings
            );

            times_file << result[1].cast<double>() << std::endl;
        }
    }
}

/**
 * @brief Read the options, start python and run the training
 * @param argc Number of words typed in the terminal
 * @param argv The words, argv[0] is the name of the program
 * @return 0 if everything is correct, 1 if there is an error
 */
int main(int argc, char* argv[]){

    const std::string config_file = argc > 1 ? argv[1] : "configs/ks1d.yaml";  // YAML file or the default if not given
    const std::string experiment = argc > 2 ? argv[2] : "";                    // Experiment or empty string if not given
    py::scoped_interpreter python;                                             // Start python

    try {
        py::module_::import("sys").attr("path").attr("insert")(0, ".");        // Add the current folder to sys.path, to be imported by python
        train(config_file, experiment);
    } catch (const std::exception& error){
        std::cerr << error.what() <<std::endl;
        return 1;
    }
    return 0;
}