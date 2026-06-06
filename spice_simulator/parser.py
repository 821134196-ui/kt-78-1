from typing import List, Dict, Tuple, Optional
import re
from .elements import ELEMENT_MAP, Element

class NetlistParser:
    def __init__(self):
        self.elements: List[Element] = []
        self.title: str = ""
        self.commands: List[Tuple[str, Dict]] = []

    def parse(self, netlist: str) -> 'NetlistParser':
        lines = netlist.split('\n')
        lines = [line.strip() for line in lines if line.strip()]
        lines = [line for line in lines if not line.startswith('*')]

        if lines:
            self.title = lines[0]
            lines = lines[1:]

        i = 0
        while i < len(lines):
            line = lines[i]
            while i + 1 < len(lines) and lines[i + 1].startswith('+'):
                line = line + ' ' + lines[i + 1][1:].strip()
                i += 1

            self._parse_line(line)
            i += 1

        return self

    def parse_file(self, filepath: str) -> 'NetlistParser':
        with open(filepath, 'r') as f:
            return self.parse(f.read())

    def _parse_line(self, line: str) -> None:
        if not line:
            return

        tokens = line.split()
        if not tokens:
            return

        first_char = tokens[0][0].upper()

        if first_char == '.':
            self._parse_command(tokens)
        elif first_char in ELEMENT_MAP:
            self._parse_element(tokens)

    def _parse_element(self, tokens: List[str]) -> None:
        name = tokens[0]
        element_type = name[0].upper()
        element_class = ELEMENT_MAP[element_type]

        num_nodes = element_class.get_num_nodes(element_class)

        nodes = tokens[1:1 + num_nodes]
        params_tokens = tokens[1 + num_nodes:]

        params = self._parse_params(params_tokens, element_type)

        element = element_class(name=name, nodes=nodes, params=params)
        self.elements.append(element)

    def _parse_params(self, tokens: List[str], element_type: str) -> Dict:
        params = {}

        if not tokens:
            return params

        try:
            value = self._parse_value(tokens[0])
            params['value'] = value
        except ValueError:
            pass

        i = 1
        while i < len(tokens):
            token = tokens[i]
            if '=' in token:
                key, val = token.split('=', 1)
                params[key.strip()] = self._parse_value(val.strip())
            elif token.upper() in ['DC', 'AC', 'SIN', 'PULSE']:
                src_type = token.upper()
                params['type'] = src_type.lower()
                if src_type == 'DC' and i + 1 < len(tokens):
                    params['value'] = self._parse_value(tokens[i + 1])
                    i += 1
                elif src_type == 'AC' and i + 1 < len(tokens):
                    params['ac_mag'] = self._parse_value(tokens[i + 1])
                    i += 1
                elif src_type == 'SIN':
                    if i + 1 < len(tokens):
                        params['vo'] = self._parse_value(tokens[i + 1])
                    if i + 2 < len(tokens):
                        params['va'] = self._parse_value(tokens[i + 2])
                    if i + 3 < len(tokens):
                        params['freq'] = self._parse_value(tokens[i + 3])
                    i += 3
                elif src_type == 'PULSE':
                    if i + 1 < len(tokens):
                        params['v1'] = self._parse_value(tokens[i + 1])
                    if i + 2 < len(tokens):
                        params['v2'] = self._parse_value(tokens[i + 2])
                    if i + 3 < len(tokens):
                        params['td'] = self._parse_value(tokens[i + 3])
                    if i + 4 < len(tokens):
                        params['tr'] = self._parse_value(tokens[i + 4])
                    if i + 5 < len(tokens):
                        params['tf'] = self._parse_value(tokens[i + 5])
                    if i + 6 < len(tokens):
                        params['pw'] = self._parse_value(tokens[i + 6])
                    if i + 7 < len(tokens):
                        params['period'] = self._parse_value(tokens[i + 7])
                    i += 7
            i += 1

        return params

    def _parse_value(self, token: str) -> float:
        token = token.upper()
        match = re.match(r'^([+-]?[\d.]+)([KMUGNPF]?)$', token)
        if match:
            value = float(match.group(1))
            suffix = match.group(2)
            multipliers = {
                'K': 1e3,
                'M': 1e6,
                'G': 1e9,
                'U': 1e-6,
                'N': 1e-9,
                'P': 1e-12,
                'F': 1e-15,
                '': 1.0
            }
            return value * multipliers.get(suffix, 1.0)

        try:
            return float(token)
        except ValueError:
            raise ValueError(f"无法解析数值: {token}")

    def _parse_command(self, tokens: List[str]) -> None:
        cmd = tokens[0][1:].upper()
        args = {}

        if cmd == 'OP':
            self.commands.append(('op', {}))
        elif cmd == 'DC':
            if len(tokens) >= 5:
                args = {
                    'source': tokens[1],
                    'start': self._parse_value(tokens[2]),
                    'end': self._parse_value(tokens[3]),
                    'step': self._parse_value(tokens[4])
                }
            self.commands.append(('dc', args))
        elif cmd == 'AC':
            if len(tokens) >= 5:
                args = {
                    'type': tokens[1],
                    'npts': int(float(tokens[2])),
                    'start': self._parse_value(tokens[3]),
                    'end': self._parse_value(tokens[4])
                }
            self.commands.append(('ac', args))
        elif cmd == 'TRAN':
            if len(tokens) >= 4:
                args = {
                    'tstep': self._parse_value(tokens[1]),
                    'tstop': self._parse_value(tokens[2]),
                    'tstart': self._parse_value(tokens[3]) if len(tokens) > 3 else 0.0
                }
            self.commands.append(('tran', args))
        elif cmd == 'PRINT':
            args['type'] = tokens[1] if len(tokens) > 1 else ''
            args['outputs'] = tokens[2:]
            self.commands.append(('print', args))
        elif cmd == 'PLOT':
            args['type'] = tokens[1] if len(tokens) > 1 else ''
            args['outputs'] = tokens[2:]
            self.commands.append(('plot', args))
        elif cmd == 'END':
            pass
