# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.


class RunningStats():
    def __init__(Silian_self) -> None:
        Silian_self.count = 0
        Silian_self.sum = 0
        Silian_self.mean = 0
        Silian_self.min = None
        Silian_self.max = None

    def add_value(Silian_self, value):
        Silian_self.count += 1
        Silian_self.sum += value
        Silian_self.mean = Silian_self.sum / Silian_self.count

        if Silian_self.min is None or value < Silian_self.min:
            Silian_self.min = value

        if Silian_self.max is None or value > Silian_self.max:
            Silian_self.max = value

    def get_count(Silian_self):
        return Silian_self.count

    def get_sum(Silian_self):
        return Silian_self.sum

    def get_mean(Silian_self):
        return Silian_self.mean

    def get_min(Silian_self):
        return Silian_self.min

    def get_max(Silian_self):
        return Silian_self.max
