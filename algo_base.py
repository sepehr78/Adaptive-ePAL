from abc import ABC


class MultiObjMaxAlgo(ABC):
    def run_one_step(self, obj_fun):
        raise NotImplementedError()
