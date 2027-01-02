/**
 * @brief Evaluate the policies from C++ using the python functions in src/ 
 */

#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
#include <pybind11/embed.h>
#include <pybind11/stl.h>

namespace py = pybind11;

const std::string PARAMS_DIR = "results/params";
const std::string FIGURES_DIR = "results/figures";
const std::string SUMMARY_FILE = "results/summary.txt";

/**
 * @brief Read the settings from the YAML file
 * @param config_file Path of the YAML file
 * @return The settings as a python dictionary
 */
py::dict load_config(const std::string& config_file){
    py::object file = py::module_::import("builtins").attr("open")(config_file);
    return py::module_::import("yaml").attr("safe_load")(file);
}

/**
 * @brief Evaluate all experiments, print the final table and save the figures
 * @param config_file Path of the YAML file
 * @param experiment Name of one experiment, all of them if not given
 */
void evaluate(const std::string& config_file, const std::string& experiment){
    // Python imports
    py::module_ jax = py::module_::import("jax");
    py::module_ jnp = py::module_::import("jax.numpy");
    py::module_ np = py::module_::import("numpy");
    py::module_ env = py::module_::import("src.envs.ks1d");
    py::module_ evaluation = py::module_::import("src.evaluation");
    py::module_ network = py::module_::import("src.model");
    py::module_ plots = py::module_::import("src.plots");

    py::dict cfg = load_config(config_file);
    std::filesystem::create_directories(FIGURES_DIR);

    py::object N = cfg["N_fine"];
    py::object L = cfg["L_domain"];
    py::object dt = cfg["dt"];
    py::list seeds = cfg["seeds"];

    py::object model = network.attr("DecentralizedControlNet")(
        py::arg("features") = py::tuple(cfg["features"]),
        py::arg("L_domain") = L,
        py::arg("n_agents") = cfg["n_agents"]
    );
    py::object dynamics = env.attr("KSDynamics")(model.attr("apply"));
    py::object xi_fixed = env.attr("get_actuators")(cfg["n_agents"], L);

    std::cout << "Creating test initial states ..." << std::endl;
    py::object key = jax.attr("random").attr("PRNGKey")(cfg["eval_seed"]);
    py::object u0_batch = env.attr("get_batch_initial_conditions")(key, cfg["eval_states"], N, L);
    py::dict energy_t, effort_t, metrics, train_times;

    // If user didn't specify an experiment, take all experiments in the file
    std::vector<std::string> names = {experiments};
    if (names.empty()){
        names = py::list(cfg["experiments"]).cast<std::vector<std::string>>();
    }

    for (const std::string& name : names){

        std::cout << "Evaluating " << name << " ..." << std::endl;

        py::list params_files;
        for (py::handle seed : seeds){
            params_files.append( PARAMS_DIR + "/" + name + "_seed" + std::to_string(seed.cast<int>()) + ".msgpack");
        }

        py::tuple result = evaluation.attr("evaluate_policies")(params_files, dynamics, u0_batch, xi_fixed, cfg);
        energy_t[name.c_string()] = result[0];
        effort_t[name.c_string()] = result[1];
        metrics[name.c_string()] = evaluation.attr("compute_metrics")(result[0], result[1]);
        train_times[name.c_string()] = np.attr("loadtxt")(PARAMS_DIR + "/" + name + "_times.txt");
    }

    std::cout << "\nMean over " << py::len(seeds) << " seeds and " << py::len(u0_batch)
                << " initial states, N=" << std::string(py::str(N)) << std::endl;
    evaluation.attr("print_summary")(metrics, train_times, SUMMARY_FILE);

    // Simulate one initial state without and with control, using mfpg policy if it was evaluated
    const std::string policy_name = metrics.contains("mfpg") ? "mfpg" : names[0];
    // py::cpp_function makes cpp function that python can use
    // [jnp] allows the lambda function to use jnp
    py::cpp_function zero_control_policy([jnp](py::object params, py::object u,
                                                py::object u_target, py::object xi){
        return jnp.attr("zeros_like")(xi);
    });
    py::object natural = env.attr("KSDynamics")(zero_control_policy);

    const std::string first_seed = py::str(seeds[0]);
    py::object params = evaluation.attr("load_params")(PARAMS_DIR + "/" + policy_name + "_seed" + first_seed + ".msgpack");
    py::tuple sim_args = py::make_tuple(
        u0_batch[py::int_(0)] , xi_fixed, jnp.attr("zeros")(N), params, cfg["eval_steps"], N, L, dt, cfg["sigma"]
    );
    py::tuple result_nat = natural.attr("unroll_controlled")(*sim_args);
    py::tuple result_ctrl = dynamics.attr("unroll_controlled")(*sim_args);

    py::print();

    plots.attr("plot_initial_states")(u0_batch[py::slice(0, 3, 1)], L, FIGURES_DIR + "/initial_states.png");
    plots.attr("plot_evolution")(result_nat[0], result_ctrl[0], L, dt, policy_name + ", seed " + first_seed, FIGURES_DIR + "/evolution.png");
    plots.attr("plot_curves")(energy_t, effort_t, dt, FIGURES_DIR + "/curves.png");
    plots.attr("plot_per_seed")(metrics, seeds, FIGURES_DIR + "/per_seed.png");
} 

/**
 * @brief Read the options, start python and run the evaluation
 * @param argc Number of words typed in the terminal
 * @param argv The words, argv[0] is the name of the program
 * @return 0 if everything is correct, 1 if there is an error
 */
int main(int argc, char* argv[]){

    const std::string config_file = argc > 1 ? argv[1] : "configs/ks1d.yaml";  // YAML file or the default if not given
    const std::string experiments = argc > 2 ? argv[2] : "";                   // Experiment or empty string if not given
    py::scoped_interpreter python;                                             // Start python

    try {
        py::module_::import("sys").attr("path").attr("insert")(0, ".");        // Add the current folder to sys.path, to be imported by python
        evaluate(config_file, experiment);
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    return 0;
}