"""
测站 LSP 参数配置管理

用法:
    python station_cfg.py list              # 列出所有已配置测站
    python station_cfg.py create <site>     # 交互式创建新测站配置
    python station_cfg.py edit <site>       # 交互式编辑已有配置
    python station_cfg.py show <site>       # 查看指定测站配置
"""

import json
import os
import sys

CONFIG_FILE = 'input/station_configs.json'

# 各字段的说明和默认值
FIELDS = [
    ('e1',         float,  5.0,  '最小仰角 (度)'),
    ('e2',         float,  9.5,  '最大仰角 (度)'),
    ('h1',         float,  6.0,  '反射面高度下限 (米)'),
    ('h2',         float,  10.0, '反射面高度上限 (米)'),
    ('peak2noise', float,  1.0,  '信噪比阈值 (peak/noise)'),
    ('ampl',       float,  1.0,  '振幅阈值'),
    ('height',     float,  None, '天线高 (米, 画绝对水位用)'),
    ('dec',        int,    1,    '降采样率'),
    ('mode',       int,    1,    '模式 (0=雪深, 1=水位)'),
    ('useref',     bool,   False, '使用参考值重算'),
    ('refr_model', str,    '1',  '折射模型 (0-6 或 NITE/MPF)'),
]

LIST_FIELDS = [
    ('freq',    'GNSS 频率列表 (逗号分隔, 如 1,2,20,5)'),
    ('azlist2', '方位角区间 (逗号分隔, 如 255,330)'),
]


def _load() -> dict:
    if not os.path.isfile(CONFIG_FILE):
        return {}
    with open(CONFIG_FILE) as f:
        return json.load(f)


def _save(data: dict):
    os.makedirs(os.path.dirname(CONFIG_FILE) or '.', exist_ok=True)
    with open(CONFIG_FILE, 'w') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write('\n')


def cmd_list():
    data = _load()
    if not data:
        print('暂无已配置测站。')
        return
    print(f'已配置测站 ({len(data)} 个):')
    for site in sorted(data):
        cfg = data[site]
        print(f'  {site}:  e1={cfg.get("e1")} e2={cfg.get("e2")} '
              f'h1={cfg.get("h1")} h2={cfg.get("h2")} '
              f'freq={cfg.get("freq")} az={cfg.get("azlist2")}')


def cmd_show(site: str):
    data = _load()
    if site not in data:
        print(f'测站 {site} 未配置。')
        sys.exit(1)
    print(json.dumps(data[site], indent=2, ensure_ascii=False))


def _input_value(prompt: str, default, cast):
    raw = input(prompt).strip()
    if not raw:
        return default
    if cast == bool:
        return raw.lower() in ('1', 'true', 'yes', 'y')
    return cast(raw)


def _input_list(prompt: str, default: list) -> list:
    raw = input(prompt).strip()
    if not raw:
        return default
    return [int(x.strip()) for x in raw.split(',') if x.strip()]


def cmd_create(site: str):
    site = site[:4].lower()
    data = _load()

    if site in data:
        print(f'测站 {site} 已有配置，使用 edit 命令修改。')
        return

    cfg = {}
    print(f'\n=== 创建测站 {site} 配置 (直接回车使用默认值) ===\n')

    for name, cast, default, desc in FIELDS:
        dsp = '不设置' if default is None else str(default)
        cfg[name] = _input_value(f'  {desc} [{dsp}]: ', default, cast)

    for name, desc in LIST_FIELDS:
        default = data.get(site, {}).get(name, [])
        cfg[name] = _input_list(f'  {desc} [{default}]: ', default)

    data[site] = cfg
    _save(data)
    print(f'\n测站 {site} 配置已保存到 {CONFIG_FILE}')


def cmd_edit(site: str):
    site = site[:4].lower()
    data = _load()

    if site not in data:
        print(f'测站 {site} 未配置，请先使用 create 命令。')
        return

    cfg = data[site]
    print(f'\n=== 编辑测站 {site} 配置 (直接回车保持原值) ===\n')

    for name, cast, _, desc in FIELDS:
        old = cfg.get(name)
        dsp = '不设置' if old is None else str(old)
        cfg[name] = _input_value(f'  {desc} [{dsp}]: ', old, cast)

    for name, desc in LIST_FIELDS:
        old = cfg.get(name, [])
        cfg[name] = _input_list(f'  {desc} [{old}]: ', old)

    data[site] = cfg
    _save(data)
    print(f'\n测站 {site} 配置已更新。')


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    cmd = sys.argv[1]

    if cmd == 'list':
        cmd_list()
    elif cmd in ('create', 'edit'):
        if len(sys.argv) < 3:
            print(f'用法: python station_cfg.py {cmd} <site>')
            return
        if cmd == 'create':
            cmd_create(sys.argv[2])
        else:
            cmd_edit(sys.argv[2])
    elif cmd == 'show':
        if len(sys.argv) < 3:
            print('用法: python station_cfg.py show <site>')
            return
        cmd_show(sys.argv[2])
    else:
        print(f'未知命令: {cmd}')
        print(__doc__)


if __name__ == '__main__':
    main()
