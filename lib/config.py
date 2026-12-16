from argparse import ArgumentParser
import os

BATCHNORM_MOMENTUM = 0.01

class Config(object):
    """Wrapper class for model hyperparameters."""

    def __init__(self):
        """
        Defaults
        """
        self.mode = None
        self.save_path = None
        self.model_path = None
        self.data_path = None
        self.datasize = None
        self.ckpt = None
        self.fine_ckpt = None
        self.optimizer = None
        self.bce_loss = None
        self.lr = 1e-5
        self.enc_layer = 1
        self.dec_layer = 3
        self.nepoch = 20
        self.world_size = 1
        self.local_rank = 0
        self.parser = self.setup_parser()
        self.args = vars(self.parser.parse_args())

        # 환경 변수에서 LOCAL_RANK를 가져오기 (torchrun 사용 시)
        if 'LOCAL_RANK' in os.environ:
            self.args['local_rank'] = int(os.environ['LOCAL_RANK'])

        self.__dict__.update(self.args)


    def setup_parser(self):
        """
        Sets up an argument parser
        :return:
        """
        parser = ArgumentParser(description='training code')
        parser.add_argument('-mode', dest='mode', help='predcls/sgcls/sgdet', default='predcls', type=str)
        parser.add_argument('-save_path', default='outputs/', type=str)
        parser.add_argument('-model_path', default=None, type=str)
        parser.add_argument('-data_path', default=os.environ.get('AG_DATA_PATH', 'data/action_genome'), type=str)
        parser.add_argument('-datasize', dest='datasize', help='mini dataset or whole', default='large', type=str)
        parser.add_argument('-fine_ckpt', dest='fine_ckpt', help='finetune checkpoint', default=None, type=str)
        parser.add_argument('-ckpt', dest='ckpt', help='checkpoint', default=None, type=str)
        parser.add_argument('-optimizer', help='adamw/adam/sgd', default='adamw', type=str)
        parser.add_argument('-lr', dest='lr', help='learning rate', default=1e-5, type=float)
        parser.add_argument('-nepoch', help='epoch number', default=50, type=float)
        parser.add_argument('-enc_layer', dest='enc_layer', help='spatial encoder layer', default=1, type=int)
        parser.add_argument('-dec_layer', dest='dec_layer', help='temporal decoder layer', default=3, type=int)
        parser.add_argument('-bce_loss', action='store_true')
        # 멀티 GPU 학습을 위한 인자 추가
        parser.add_argument('--world-size', default=1, type=int, help='Number of GPUs to use')
        parser.add_argument('--local_rank', default=0, type=int, help='Local rank for distributed training')

        return parser
