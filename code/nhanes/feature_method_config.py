
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / 'configs/nhanes.yml'
METHODS = ('GRASP',
    'GRASP_GAMMA2',
    'GRASP_GAMMA3',
    'GRASP_GAMMA4',
    'GRASP_GAMMA5',
    'GRASP_GAMMA10',
    'LASSO_LOGISTIC',
    'mySHAP',
    'LASSOCOX',
    'AFS',
    'PLAIN_GROUP_LASSO',
    'ADAPTIVE_GROUP_LASSO',
    'ELASTIC_NET',
    'STABILITY_SELECTION',
    'BORUTA')


def resolve_path(value, name):


    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()

def load_config(path=None, required=('data_dir',)):
    path = Path(path or DEFAULT_CONFIG_PATH).resolve()

    with path.open(encoding='utf-8-sig') as stream:
        config = yaml.safe_load(stream)
    methods = config['methods']
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError('Select distinct registered NHANES methods')
    if config['reference'] not in methods:
        raise ValueError('The configured reference must be selected')
    for key in ('data_dir', 'output_dir', 'dictionary', 'shap_file'):

        value = config.get(key, '')
        config[key] = resolve_path(value, key) if value else None
        if key in required and config[key] is None:
            raise ValueError('Set a nonempty path for ' + key)
    if config['output_dir'] is None:
        raise ValueError('Set a nonempty output_dir')
    data = config['data_dir']
    output = config['output_dir']
    if data is not None and (data == output or data in output.parents or output in data.parents):
        raise ValueError('Keep input data and analysis outputs in separate directories')
    return config




def normalize_readouts(readouts=None, survival=True):
    allowed = ('lr', 'cox') if survival else ('lr',)
    requested = list(allowed) if readouts is None else list(readouts)
    if not requested or len(set(requested)) != len(requested) or set(requested) - set(allowed):
        raise ValueError('NHANES evaluation supports lr and cox readouts')
    return [name for name in allowed if name in requested]

def classification_factories(evaluator, readouts=None):
    return evaluator._classification_models() if 'lr' in normalize_readouts(readouts) else {}
