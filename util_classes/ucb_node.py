import numpy as np

import tensorflow as tf

from util_classes.hypercube import Hypercube

"""
This represents a node as discussed in the paper.
"""


class UcbNode:
    conf_hyperrect: tf.Tensor
    hypercube_list: np.ndarray

    # The node obj is simply used to visualize the tree

    def __init__(self, parent_node, h, hypercube_list, conf_hyperrect, index=0, children=None):
        """

        :param parent_node: The parent node of this node
        :param h: This is h in the paper
        :param hypercube_list: The list of hypercube regions associated with this bide
        :param conf_hyperrect: A (2, m) np array, where m is the dimension of f. This is R_t(x_{h,i}) in the paper
        note that the first and second row are the bottom-left and top-right corners of R_t(x_{h,i})
        :param index: This is i in the paper
        :param children: The children of this node
        """
        self.index = index
        self.parent_node = parent_node
        self.h = h
        self.hypercube_list = hypercube_list
        self.conf_hyperrect = conf_hyperrect
        self.children = children
        self.dimension = self.hypercube_list[0].get_dimension()

    def reproduce(self, N):
        """
        This fun creates N new nodes and assigns regions (i.e. hypercubes) to them.
        :return: A list of the N new nodes.
        """
        if len(self.hypercube_list) == 1:
            num_new_hypercubes = 2 ** self.dimension
            new_hypercubes = np.empty(num_new_hypercubes, dtype=Hypercube)
            new_hypercube_length = self.hypercube_list[0].length / 2
            old_center = self.hypercube_list[0].center
            for i in range(num_new_hypercubes):
                center_translation = np.fromiter(
                    map(lambda x: new_hypercube_length / 2 if x == '1' else -new_hypercube_length / 2,
                        list(bin(i)[2:].zfill(self.dimension))), dtype=np.float)
                new_hypercubes[i] = Hypercube(new_hypercube_length, old_center + center_translation)
            children_hypercubes = np.split(new_hypercubes, N)

        else:
            children_hypercubes = np.split(self.hypercube_list, N)

        children_nodes = []
        for i, hcube_arr in enumerate(children_hypercubes):
            children_nodes.append(UcbNode(self, self.h + 1, hcube_arr, self.conf_hyperrect, self.index * N + i + 1))
        #children_nodes = list(map(lambda hcube_arr: UcbNode(self, self.h + 1, hcube_arr), children_hypercubes))
        self.children = children_nodes
        return children_nodes

    def contains_context(self, context):
        for hypercube in self.hypercube_list:
            if hypercube.is_pt_in_hypercube(context):
                return True
        return False

    def __str__(self):
        return str(self.h) + ": " + str(self.hypercube_list)

    def __repr__(self):
        return self.__str__()
