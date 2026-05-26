# E-band Frequency Scanner for 

A small Python tool for scanning E-band frequency groups with an RTL-SDR. Built for quick IEM frequency scans. 

The script scans each preset frequency, checks a frequency window around it, and recommends the group with the most available channels.

## Requirements

- Python 3
- RTL-SDR dongle (I used RTL-SDR V3: https://www.rtl-sdr.com/rtl-sdr-blog-v-3-dongles-user-guide/)
- RTL-SDR system drivers
- Python packages:
  - numpy
  - pyrtlsdr

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt