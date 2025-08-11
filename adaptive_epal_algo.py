import os
import time

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # disable tensorflow printing logging messages

import tensorflow as tf

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.experimental.list_logical_devices('GPU')
    except RuntimeError as e:
        print(e)

from typing import Set
import gpflow as gp
import numpy as np
from numba import njit, prange

from algo_base import MultiObjMaxAlgo
from util_classes.hypercube import Hypercube
from util_classes.ucb_node import UcbNode


class AdaptiveEpal(MultiObjMaxAlgo):
    undecided_set: Set[UcbNode]
    decided_set: Set[UcbNode]

    def __init__(self, input_dim, fun_dim, kernel, use_sparse, epsilon_vect, noise_variance, N, rho, v1, v2, delta, C_k,
                 num_inducing=None, seed=873535, scale_vh=False, h_max_limit=None, debugging_mode=False):
        """
        :param input_dim: The dimension of the design space.
        :param fun_dim: The dimension of the function to be maximized. Represented by m in the paper
        :param kernel: The kernel to be used for the GP posterior updates.
        :param use_sparse: Whether to use Sparse GPs for updating the posterior.
        :param epsilon_vect: The epsilon vector
        :param num_inducing: Number of inducing points to use ff use_sparse is True. Otherwise will be ignored,
        :param seed: For reproducibility and debugging. If set to None, rng will be seeded randomly.
        """
        self.noise_variance = noise_variance
        self.fun_dim = fun_dim
        self.input_dim = input_dim
        self.kernel = gp.utilities.freeze(kernel)
        self.use_sparse = use_sparse
        self.epsilon_vect = epsilon_vect
        self.min_eps = np.min(epsilon_vect)
        self.delta = delta
        self.C_k = C_k
        if self.use_sparse:
            assert num_inducing is not None
        self.num_inducing = num_inducing

        self.rng = np.random.default_rng(seed) if seed else np.random.default_rng()

        # set default float type to float32 for faster GPU operation
        gp.config.set_default_float(tf.float64)

        # set up model
        inducing_pts = np.zeros((1, self.input_dim))

        # create multi-output inducing variables from inducing_pts
        iv = gp.inducing_variables.SharedIndependentInducingVariables(
            gp.inducing_variables.InducingPoints(inducing_pts)
        )

        self.model = gp.models.SVGP(self.kernel, gp.likelihoods.Gaussian(self.noise_variance), inducing_variable=iv,
                                    num_latent_gps=self.fun_dim)

        # ensure that neither the kernel nor likelihood hyperparameters are optimized during posterior update
        gp.set_trainable(self.model.kernel, False)
        gp.set_trainable(self.model.likelihood, False)
        gp.set_trainable(self.model.inducing_variable, False)

        # freeze model and reset bijectors so model can be pickled for multi-threading
        self.model = gp.utilities.reset_cache_bijectors(self.model)
        self.model = gp.utilities.freeze(self.model)

        # since we use SVGP and SVGP does not have a closed-form for the posterior update, we must use an optimizer to
        # find the posterior. Note that we do NOT update the kernel or likelihood hyperparameters and only the mu
        # and sigma of the GP
        self.optimizer = gp.optimizers.NaturalGradient(gamma=1.0)

        # set up the tree
        self.N = N
        self.rho = rho
        self.v2 = v2
        self.v1 = v1
        self.initial_hypercube = Hypercube(1, np.full(input_dim, 0.5))  # this is called x_{0,1} in the paper

        # the initial conf. hyper-rectangle is R^m, so the lower point is -inf and upper point is inf
        init_conf_rect = np.vstack([np.full(fun_dim, -np.inf), np.full(fun_dim, np.inf)])
        self.root_node = UcbNode(None, 0, [self.initial_hypercube], init_conf_rect)

        # initialize the sets
        self.undecided_set = {self.root_node}
        self.decided_set = set()

        self.t = 1
        self.tau = 0

        # initialize observation arrays
        self.obs_x_arr = np.zeros((1, self.input_dim), dtype=np.float64)
        self.obs_y_arr = np.zeros((1, self.fun_dim), dtype=np.float64)
        self.observations = []  # list of (t, x, y) pair of observations

        # initialize parameters used for computing beta_t and v_h
        # self.C_k = 1  # because both l and d are Euclidean metric
        self.alpha = 1
        D_1 = self.input_dim
        C_1 = C_k
        # C_1 = 2 ** (3 * D_1 * 11)  # C1 >= 2 ^ (3D(h_max+1))

        eta_1 = 0.991500670756754  # computed using Mathematica
        eta_2 = 2.694507505471502
        self.C_2 = 2 * np.log(2 * C_1 ** 2 * np.pi ** 2 / 6)  # from Corollary 1
        self.C_3 = eta_1 + eta_2 * np.sqrt(2 * D_1 * self.alpha * np.log(2))  # from Corollary 1

        self.unchanged_node_set = set()

        self.v_h_mult = 1
        self.h_max = 1
        self.limit_h_max = False
        while 16 * self.fun_dim * self.get_vh(self.h_max) > self.min_eps ** 2:
            self.h_max += 1

        if scale_vh:
            for i in range(10):
                # compute h_max as given in Lemma 4
                self.h_max = 1
                while 16 * self.fun_dim * self.get_vh(self.h_max) > self.min_eps ** 2:
                    self.h_max += 1
                print(f"h_max is {self.h_max}")

                # adjust v_h and beta_t so initial hyperrects are not massive
                lower_index = np.full(self.fun_dim, -np.inf)
                upper_index = np.full(self.fun_dim, np.inf)
                self.v_h_mult = 1.3
                while np.all(lower_index < -10) or np.all(upper_index > 10):
                    self.v_h_mult /= 1.3
                    context_list = [[np.full(self.input_dim, 0.25), np.full(self.input_dim, 0.5)]]
                    context_tensor = tf.convert_to_tensor(context_list, dtype=tf.float64)
                    mean_tensor, var_tensor = self.model.predict_f(context_tensor)
                    h_arr = np.array([1])
                    lower_indices, upper_indices = self.compute_lower_upper_indices(h_arr, mean_tensor, var_tensor)
                    lower_index = lower_indices[0]
                    upper_index = upper_indices[0]

            print(f"V_h multiplier is {self.v_h_mult}")
            print(f"h_max is {self.h_max}")

        if h_max_limit is not None:
            print(f"Theoretical h_max is {self.h_max}")
            self.h_max = h_max_limit
            self.limit_h_max = True

        # self.h_max = 10
        print(f"Set h_max is {self.h_max}")

        self.debug_mode = debugging_mode
        if debugging_mode:
            self.time_taken_dict = dict()

    def run_one_step(self, sample_fun):
        """
        Runs one iteration of the algorithm
        :param sample_fun: the objective function (with noise). Takes as input x (dimension: self.input_dim) and
        outputs y (dimension: self.fun_dim)
        :return: None if the undecided set is still not empty (i.e., algorithm not terminated) and the decided set
        otherwise
        """
        node: UcbNode

        if len(self.undecided_set) == 0:
            return self.decided_set

        active_nodes_set = self.undecided_set.union(self.decided_set)

        if self.t > 1:  # if we are in the first round skip to refining
            # MODELING PHASE
            # only update the confidence hyperrect of nodes whose conf hyperrect has changed
            if self.debug_mode:
                starting_time = time.time()
            changed_set = active_nodes_set.difference(self.unchanged_node_set)
            if len(changed_set) > 0:
                context_list = [[node.hypercube_list[0].center, node.parent_node.hypercube_list[0].center] for node in
                                changed_set]
                context_tensor = tf.convert_to_tensor(context_list, dtype=tf.float64)

                # mean_tensor and var_tensor have shape (len(changed_set), 2, fun_dim)
                mean_tensor, var_tensor = self.model.predict_f(context_tensor)
                h_arr = np.array([node.h for node in changed_set])
                lower_indices, upper_indices = self.compute_lower_upper_indices(h_arr, mean_tensor, var_tensor)
                update_node_hyperrect(changed_set, lower_indices, upper_indices)

                self.unchanged_node_set.update(changed_set)

            if self.debug_mode:
                self.time_taken_dict["modeling"] = self.time_taken_dict.get("modeling", []) + [
                    time.time() - starting_time]
            # find the pessimistic set
            # find the indices of nodes x where there exists no y s.t. min(R(x)) <= min(R(y))
            if self.debug_mode:
                starting_time = time.time()
            active_nodes_arr = np.array(list(active_nodes_set))

            min_conf_rect = np.array([node.conf_hyperrect[0] for node in active_nodes_arr])
            pess_indices = find_pess_set(min_conf_rect)
            if self.debug_mode:
                self.time_taken_dict["pessimistic"] = self.time_taken_dict.get("pessimistic", []) + [
                    time.time() - starting_time]

            # DISCARDING
            # find min(R_t) of pess set
            if self.debug_mode:
                starting_time = time.time()
            if np.count_nonzero(pess_indices) > 0:
                pess_min_conf_rect = min_conf_rect[pess_indices]
                pess_set = set(active_nodes_arr[pess_indices])
                undec_minus_pess = np.array(list(self.undecided_set.difference(pess_set)))
                max_conf_rect_ump = np.array([node.conf_hyperrect[1] for node in undec_minus_pess])
                if len(max_conf_rect_ump) > 0:
                    indices_to_discard = get_nodes_discard_indices(max_conf_rect_ump, self.epsilon_vect, pess_min_conf_rect)

                    nodes_to_discard = undec_minus_pess[indices_to_discard]
                    self.undecided_set.difference_update(nodes_to_discard)
                if len(self.undecided_set) == 0:
                    return self.decided_set
                # nodes_to_remove = set()
                # for node in self.undecided_set.difference(pess_set):
                #     # check if any min(R_t) from the pessimistic set epsilon dominates the node's max(R_t)
                #     if np.any(np.all(node.conf_hyperrect[1] <= self.epsilon_vect + pess_min_conf_rect, axis=1)):
                #         nodes_to_remove.add(node)
                # self.undecided_set.difference_update(nodes_to_remove)

            if self.debug_mode:
                self.time_taken_dict["discarding"] = self.time_taken_dict.get("discarding", []) + [
                    time.time() - starting_time]

            # EPSILON COVERING
            if self.debug_mode:
                starting_time = time.time()
            w_set = self.undecided_set.union(self.decided_set)
            max_conf_rect = np.array([node.conf_hyperrect[1] for node in w_set])

            if self.debug_mode:
                self.time_taken_dict["covering1"] = self.time_taken_dict.get("covering1", []) + [
                    time.time() - starting_time]
                starting_time = time.time()

            undecided_list = np.array(list(self.undecided_set))
            node_min_hyperrects = np.array([node.conf_hyperrect[0] for node in undecided_list])
            move_indices = get_node_move_indices(node_min_hyperrects, self.epsilon_vect, max_conf_rect)
            nodes_to_move_to_decided = undecided_list[move_indices]

            if self.debug_mode:
                self.time_taken_dict["covering2"] = self.time_taken_dict.get("covering2", []) + [
                    time.time() - starting_time]
                starting_time = time.time()

            # move nodes that are in O_e from undecided to decided set
            self.undecided_set.difference_update(nodes_to_move_to_decided)
            if len(nodes_to_move_to_decided) > 0:
                print(f"Added {len(nodes_to_move_to_decided)} nodes to the decided set")
            self.decided_set.update(nodes_to_move_to_decided)

            if self.debug_mode:
                self.time_taken_dict["covering3"] = self.time_taken_dict.get("covering3", []) + [
                    time.time() - starting_time]
                starting_time = time.time()

            # REFINING
            # find the node in w_set largest diameter
            if self.debug_mode:
                starting_time = time.time()
            node_diam_dict = {node: np.linalg.norm(node.conf_hyperrect[1] - node.conf_hyperrect[0]) for node in w_set}
            largest_diam_node: UcbNode = max(node_diam_dict.items(), key=lambda item: item[1])[0]  # [0] to get the node
        else:  # this else only runs when we are in the first round
            largest_diam_node = self.root_node

        if self.check_refining_cond(largest_diam_node):
            # refine the node
            children = largest_diam_node.reproduce(self.N)
            set_to_update = self.undecided_set if largest_diam_node in self.undecided_set else self.decided_set
            set_to_update.remove(largest_diam_node)
            if largest_diam_node in self.unchanged_node_set:
                self.unchanged_node_set.remove(largest_diam_node)
            set_to_update.update(children)
        else:
            # make observation
            obs_x = largest_diam_node.hypercube_list[0].center
            obs_y = np.array(sample_fun(obs_x))
            if np.all(self.obs_x_arr == 0):  # check if initial observation
                self.obs_x_arr[0] = obs_x
                self.obs_y_arr[0] = obs_y.reshape(self.fun_dim)
            else:
                self.obs_x_arr = np.append(self.obs_x_arr, obs_x.reshape(1, -1).astype(np.float64), axis=0)
                self.obs_y_arr = np.append(self.obs_y_arr, obs_y.reshape(1, -1).astype(np.float64), axis=0)
            self.observations.append((self.t, obs_x, obs_y))

            self.update_posterior()
            self.tau += 1

        if self.debug_mode and self.t > 1:
            self.time_taken_dict["refining"] = self.time_taken_dict.get("refining", []) + [time.time() - starting_time]
        self.t += 1
        return None

    def update_node_hyperrect_new(self, node, mean, var):
        lower_index, upper_index = self.get_lower_upper_index_vectors(node, mean, var)
        conf_hyperrect = node.conf_hyperrect  # R_{t-1}

        # find the intersection of R_{t-1} with Q_t
        new_conf_rect_lower = np.maximum(conf_hyperrect[0], lower_index)
        new_conf_rect_upper = np.minimum(conf_hyperrect[1], upper_index)
        if np.any(new_conf_rect_lower > new_conf_rect_upper):
            # no intersection between Q_t and R_{t-1}, so the V_h and beta_t factors are problematic
            print(f"WARNING: node {node} lower ({lower_index}) and upper ({upper_index}) have no intersection with"
                  f"its cumulative hyperrect ({conf_hyperrect})!")
            # keep the new hyperrect
        node.conf_hyperrect = np.vstack([new_conf_rect_lower, new_conf_rect_upper])
        return {node: (lower_index, upper_index)}

    def update_posterior(self):
        # reinitialize model
        # set inducing points then compute posterior
        num_inducing = min(self.obs_x_arr.shape[0], self.num_inducing) if self.use_sparse else self.obs_x_arr.shape[0]

        # randomly pick points among training samples
        inducing_indices = self.rng.choice(np.arange(self.obs_x_arr.shape[0]), num_inducing, replace=False)
        inducing_pts = self.obs_x_arr[inducing_indices].copy()

        # create multi-output inducing variables from inducing_pts
        iv = gp.inducing_variables.SharedIndependentInducingVariables(
            gp.inducing_variables.InducingPoints(inducing_pts)
        )

        self.model = gp.models.SVGP(self.kernel, gp.likelihoods.Gaussian(self.noise_variance), inducing_variable=iv,
                                    num_latent_gps=self.fun_dim)

        # ensure that neither the kernel nor likelihood hyperparameters are optimized during posterior update
        gp.set_trainable(self.model.kernel, False)
        gp.set_trainable(self.model.likelihood, False)
        gp.set_trainable(self.model.inducing_variable, False)

        # compute posterior
        training_loss = self.model.training_loss_closure((self.obs_x_arr, self.obs_y_arr), compile=False)
        self.optimizer.minimize(training_loss, [(self.model.q_mu, self.model.q_sqrt)])

        # reset the dict mapping node context (x) to mean, std
        self.unchanged_node_set.clear()
        self.model = gp.utilities.reset_cache_bijectors(self.model)
        self.model = gp.utilities.freeze(self.model)

    def get_gp_mean_var(self, context):
        mean, var = self.model.predict_f(context.reshape(1, -1).astype(np.float64))
        return mean[0], var[0]

    def get_lower_upper_index_vectors(self, node: UcbNode, mean, var):
        mean_vect = mean[0]
        p_mean_vect = mean[1]
        var_vect = var[0]
        p_var_vect = var[1]

        beta = self.get_beta()
        vh = self.get_vh(node.h)
        vh_p = self.get_vh(node.h - 1) if node.h - 1 > 0 else 0  # if node.h=0 then node is child of parent node and
        # no observations have been made so mean_vect - beta * var_vect = p_mean_vect - beta * p_var_vect

        lower_index, upper_index = get_lower_upper_index_vectors(mean_vect.numpy(), var_vect.numpy(),
                                                                 p_mean_vect.numpy(), p_var_vect.numpy(), beta,
                                                                 vh, vh_p)

        return lower_index, upper_index

    def get_vh(self, h):
        if self.limit_h_max and h >= self.h_max:
            return 0

        alpha = self.alpha
        C_k = self.C_k
        C_2 = self.C_2
        D_1 = self.fun_dim
        C_3 = self.C_3

        return self.v_h_mult * get_vh(alpha, C_k, C_2, D_1, C_3, self.v1, self.rho, h, self.N, self.fun_dim, self.delta)

    def get_beta(self):
        return get_beta(self.fun_dim, self.N, self.h_max, self.tau, self.delta) * self.v_h_mult ** 2

    def check_refining_cond(self, node: UcbNode):
        if node is self.root_node:
            return True
        _, var = self.get_gp_mean_var(node.hypercube_list[0].center)
        return check_refining_cond(var.numpy(), self.get_beta(), self.fun_dim, self.get_vh(node.h))

    def compute_lower_upper_indices(self, h_arr, mean_tensor, var_tensor):
        """
        :param h_arr: list of h of each node corresponding to mean/var tensors
        :param mean_tensor: mean_tensor and var_tensor contain the mean,var for nodes and and their parents
        they both have shape (len(changed_set), 2, fun_dim)
        :return: two arrays, one for lower and one for upper indices
        """
        mean_vect = mean_tensor[:, 0, :].numpy()  # posterior mean of the node's (center) context
        var_vect = var_tensor[:, 0, :].numpy()  # posterior var of the node's (center) context
        p_mean_vect = mean_tensor[:, 1, :].numpy()  # posterior mean of the node's parent's (center) context
        p_var_vect = var_tensor[:, 1, :].numpy()  # posterior var of the node's parent's (center) context

        beta = self.get_beta()
        D_1 = self.fun_dim
        vh_limit = self.h_max if self.limit_h_max else np.inf
        return compute_lower_upper_indices(beta, h_arr, mean_vect, var_vect, p_mean_vect, p_var_vect, self.alpha,
                                           self.C_k, self.C_2, D_1, self.C_3, self.v1, self.rho, self.N, self.fun_dim,
                                           self.delta, self.v_h_mult, vh_limit)


def update_node_hyperrect(nodes, lower_indices, upper_indices):
    for i, node in enumerate(nodes):
        conf_hyperrect = node.conf_hyperrect  # R_{t-1}

        # find the intersection of R_{t-1} with Q_t
        new_conf_rect_lower = np.maximum(conf_hyperrect[0], lower_indices[i])
        new_conf_rect_upper = np.minimum(conf_hyperrect[1], upper_indices[i])
        if np.any(new_conf_rect_lower > new_conf_rect_upper):
            # no intersection between Q_t and R_{t-1}, so the V_h and beta_t factors are problematic
            print(
                f"WARNING: node {node} lower ({lower_indices[i]}) and upper ({upper_indices[i]}) have no intersection with"
                f"its cumulative hyperrect ({conf_hyperrect})!")

            # keep the new hyperrect
            new_conf_rect_lower = lower_indices[i]
            new_conf_rect_upper = upper_indices[i]
        node.conf_hyperrect = np.vstack([new_conf_rect_lower, new_conf_rect_upper])


@njit(parallel=True)
def compute_lower_upper_indices(beta, h_arr, mean_vect, var_vect, p_mean_vect, p_var_vect, alpha, C_k, C_2, D_1, C_3,
                                v1, rho, N, fun_dim, delta, v_h_mult, vh_limit):
    lower_indices_arr = np.zeros((len(h_arr), fun_dim))
    upper_indices_arr = np.zeros((len(h_arr), fun_dim))
    for i in prange(len(h_arr)):
        h = h_arr[i]
        vh = v_h_mult * get_vh(alpha, C_k, C_2, D_1, C_3, v1, rho, h, N, fun_dim, delta) if h < vh_limit else 0
        vh_p = v_h_mult * get_vh(alpha, C_k, C_2, D_1, C_3, v1, rho, h - 1, N, fun_dim, delta) if h - 1 > 0 else 0
        lower_indices_arr[i], upper_indices_arr[i] = \
            get_lower_upper_index_vectors(mean_vect[i], var_vect[i], p_mean_vect[i], p_var_vect[i], beta, vh, vh_p)
    return lower_indices_arr, upper_indices_arr


@njit
def get_beta(fun_dim, N, h_max, tau, delta):
    # from Lemma 6
    return 2 * np.log(2 * fun_dim * np.pi ** 2 * N ** (h_max + 1) * (tau + 1) ** 2 / (3 * delta))


@njit
def get_vh(alpha, C_k, C_2, D_1, C_3, v1, rho, h, N, fun_dim, delta):
    term_v1_rho = (v1 * rho ** h) ** alpha
    term_1 = 4 * C_k * term_v1_rho
    sqrt_term_1 = C_2 + 2 * np.log(2 * (h * np.pi) ** 2 * fun_dim / (6 * delta))
    sqrt_term_2 = h * np.log(N) + np.maximum(0.0, -4 * (D_1 / alpha) * np.log(C_k * term_v1_rho))

    V_h = term_1 * (np.sqrt(sqrt_term_1 + sqrt_term_2) + C_3)
    return V_h


@njit
def get_lower_upper_index_vectors(mean_vect, var_vect, p_mean_vect, p_var_vect, beta, vh, vh_p):
    lower_b = np.maximum(mean_vect - np.sqrt(beta * var_vect), p_mean_vect - np.sqrt(beta * p_var_vect) - vh_p)
    upper_b = np.minimum(mean_vect + np.sqrt(beta * var_vect), p_mean_vect + np.sqrt(beta * p_var_vect) + vh_p)

    lower_index = lower_b - vh
    upper_index = upper_b + vh

    return lower_index, upper_index


@njit
def check_refining_cond(var, beta, fun_dim, vh):
    lhs = np.sqrt(beta) * np.linalg.norm(np.sqrt(var))
    rhs = np.sqrt(fun_dim) * vh
    return lhs <= rhs


# this function is equivalent to checking not np.any(np.all(node_min_hyperrect + epsilon_vect <= max_conf_rect, axis=1))
# for each node
@njit(parallel=True)
def get_node_move_indices(min_conf_rect, epsilon_vect, max_conf_rect):
    num_min_rects = len(min_conf_rect)
    num_max_rects = len(max_conf_rect)
    move_nodes_indices = np.zeros(num_min_rects, dtype=np.bool_)
    epsilon_mat = epsilon_vect.repeat(num_max_rects).reshape(min_conf_rect.shape[1], num_max_rects).T
    result = np.ones((num_min_rects, num_max_rects), dtype=np.bool_)
    for i in prange(num_min_rects):
        node_min_hyperrect = min_conf_rect[i]

        # since njit parallel does not support broadcasting, manually repeat the array to replicate broadcasting
        min_conf_rep = node_min_hyperrect.repeat(num_max_rects).reshape(min_conf_rect.shape[1], num_max_rects).T
        bool_exp = min_conf_rep + epsilon_mat <= max_conf_rect
        for j in range(bool_exp.shape[1]):
            result[i] &= bool_exp[:, j]
        if not np.any(result[i]):
            move_nodes_indices[i] = True
    return move_nodes_indices


# this function is equivalent to [i for i in active_node_indices if not np.any(np.all(min_conf_rect[i] <=
# min_conf_rect[active_node_indices != i], axis=1))]
@njit(parallel=True)
def find_pess_set(min_conf_rect):
    num_rects = len(min_conf_rect)
    indices_pess = np.zeros(num_rects, dtype=np.bool_)
    result = np.ones((num_rects, num_rects), dtype=np.bool_)
    for i in prange(num_rects):
        # since njit parallel does not support broadcasting, manually repeat the array to replicate broadcasting
        min_conf_rep = min_conf_rect[i].repeat(num_rects).reshape(min_conf_rect.shape[1], num_rects).T
        bool_exp = min_conf_rep <= min_conf_rect
        bool_exp[i, :] = False  # make sure to not compare node's min with itself
        for j in range(bool_exp.shape[1]):
            result[i] &= bool_exp[:, j]
        if not np.any(result[i]):
            indices_pess[i] = True
    return indices_pess


# this function takes the max conf rects of nodes in undecided minus pessimistic set and the min conf rects of
# the nodes in the pessimistic set and then returns indices of nodes to discard
# it is equivalent to checking
# if np.any(np.all(max_conf_rect[i] <= self.epsilon_vect + pess_min_conf_rect, axis=1)) for every node
@njit(parallel=True)
def get_nodes_discard_indices(max_conf_rect, epsilon_vect, pess_min_conf_rect):
    num_node_rects = len(max_conf_rect)
    num_pess_rects = len(pess_min_conf_rect)
    discard_nodes_indices = np.zeros(num_node_rects, dtype=np.bool_)
    epsilon_mat = epsilon_vect.repeat(num_pess_rects).reshape(max_conf_rect.shape[1], num_pess_rects).T
    result = np.ones((num_node_rects, num_pess_rects), dtype=np.bool_)
    for i in prange(num_node_rects):
        node_max_hyperrect = max_conf_rect[i]

        # since njit parallel does not support broadcasting, manually repeat the array to replicate broadcasting
        max_conf_rep = node_max_hyperrect.repeat(num_pess_rects).reshape(max_conf_rect.shape[1], num_pess_rects).T
        bool_exp = max_conf_rep <= pess_min_conf_rect + epsilon_mat
        for j in range(bool_exp.shape[1]):
            result[i] &= bool_exp[:, j]
        if np.any(result[i]):
            discard_nodes_indices[i] = True
    return discard_nodes_indices


# OLD UNUSED FUNCTIONS:
@njit
def find_pess_set_old(min_conf_rect):
    num_rects = len(min_conf_rect)
    active_node_indices = np.arange(num_rects)
    indices_pess = np.zeros(num_rects, dtype=np.bool_)
    result = np.zeros(num_rects - 1, dtype=np.bool_)
    for i in prange(num_rects):
        # since njit parallel does not support broadcasting, manually repeat the array to replicate broadcasting
        min_conf_rep = min_conf_rect[i].repeat(num_rects - 1).reshape(min_conf_rect.shape[1], num_rects - 1).T
        bool_exp = min_conf_rep <= min_conf_rect[active_node_indices != i]
        for j in range(bool_exp.shape[1]):
            if j == 0:
                result[:] = bool_exp[:, j]
            else:
                result &= bool_exp[:, j]
        if not np.any(result):
            indices_pess[i] = True
    return indices_pess


@njit
def get_node_move_indices_old(node_min_hyperrects, epsilon_vect, max_conf_rect):
    move_nodes_indices = np.zeros(len(node_min_hyperrects), dtype=np.bool_)
    for i in np.arange(len(node_min_hyperrects)):
        node_min_hyperrect = node_min_hyperrects[i]
        bool_exp = node_min_hyperrect + epsilon_vect <= max_conf_rect
        for j in range(bool_exp.shape[1]):
            if j == 0:
                result = bool_exp[:, j]
            else:
                result &= bool_exp[:, j]
        if not np.any(result):
            move_nodes_indices[i] = True
    return move_nodes_indices
