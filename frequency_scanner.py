import numpy as np
from rtlsdr import RtlSdr

# LD Systems MEI 1000 G2 groups and frequencies.
groups = {
    1: [863.100, 863.500, 864.300, 864.900, 823.100, 823.500, 824.100, 825.500, 826.300, 828.900, 830.100, 831.900],
    2: [863.100, 863.500, 864.000, 864.800, 823.100, 823.700, 824.700, 825.800, 826.500, 827.700, 829.100, 830.600],
    3: [863.200, 863.700, 864.100, 864.800, 823.200, 823.800, 824.600, 825.600, 826.800, 828.100, 829.600, 831.300],
    4: [863.150, 863.550, 864.050, 864.850, 823.150, 823.750, 824.750, 825.850, 826.550, 827.750, 829.150, 831.650],
    5: [863.150, 863.950, 864.450, 864.850, 823.100, 823.700, 824.700, 825.800, 826.500, 827.700, 829.100, 830.600],
    6: [863.100, 863.700, 864.500, 864.900, 823.100, 823.600, 824.600, 825.300, 826.200, 827.300, 829.200, 831.600],
    7: [863.250, 863.650, 864.150, 864.750, 823.150, 823.850, 824.850, 825.650, 826.850, 828.250, 829.550, 831.150],
    8: [863.250, 863.850, 864.350, 864.750, 823.250, 823.950, 824.950, 825.750, 826.950, 828.350, 829.650, 831.250],
}


def get_spectrum(sdr, center_freq_mhz, sample_count=256 * 1024):
    """
    Tune to center_freq_mhz and return frequency offsets and normalized FFT power.

    The returned power_db is a relative dBFS-like scale.
    """

    sdr.center_freq = center_freq_mhz * 1e6

    samples = sdr.read_samples(sample_count)

    window = np.hanning(len(samples))
    # window = np.blackmanharris(len(samples)) # Option 2
    samples_windowed = samples * window

    spectrum = np.fft.fftshift(np.fft.fft(samples_windowed))

    # Normalize by sample count so FFT size does not inflate the dB values.
    spectrum = spectrum / len(samples)

    power = np.abs(spectrum) ** 2

    power_db = 10 * np.log10(power + 1e-12)

    offsets_hz = np.fft.fftshift(
        np.fft.fftfreq(len(samples), d=1 / sdr.sample_rate)
    )

    return offsets_hz, power_db


def measure_window_power(offsets_hz, power_db, start_hz, stop_hz):
    """
    Measure signal level inside one frequency window.

    Uses a percentile instead of the absolute maximum.
    This ignores tiny one-bin spikes but still catches real signals.
    """


    mask = (offsets_hz >= start_hz) & (offsets_hz < stop_hz)

    if not np.any(mask):
        return None
    
    percentile = 95
    window_power_db = np.percentile(power_db[mask], percentile)

    return window_power_db


def scan_frequency_windows(
    sdr,
    freq_mhz,
    threshold_db,
    scan_width_hz=400_000,
    window_width_hz=50_000,
):
    """
    Scan scan_width_hz around freq_mhz.

    Returns:
        available: True or False
        window_results: list with per-window results
    """

    offsets_hz, power_db = get_spectrum(sdr, freq_mhz)

    window_results = []

    current = -scan_width_hz
    while current < scan_width_hz:
        window_start = current
        window_stop = current + window_width_hz

        max_power_db = measure_window_power(
            offsets_hz,
            power_db,
            window_start,
            window_stop
        )

        if max_power_db is None:
            busy = True
        else:
            busy = max_power_db > threshold_db

        window_results.append({
            "start_hz": window_start,
            "stop_hz": window_stop,
            "max_power_db": max_power_db,
            "busy": busy,
        })

        current = window_stop

    available = all(not result["busy"] for result in window_results)

    return available, window_results


def print_window_report(freq_mhz, window_results):
    """
    Print scan result for one frequency.
    """

    print()
    print("Frequency:", freq_mhz, "MHz")
    print("Window results:")

    for result in window_results:
        start_khz = result["start_hz"] / 1000
        stop_khz = result["stop_hz"] / 1000
        power = result["max_power_db"]
        busy = result["busy"]

        status = "BUSY" if busy else "free"

        if power is None:
            power_text = "None"
        else:
            power_text = f"{power:.1f}"

        print(
            f"  {start_khz:>7.0f} kHz to {stop_khz:>7.0f} kHz:"
            f" {power_text:>7} dB  {status}"
        )

def scan_channel(
    sdr,
    channel_index,
    freq_mhz,
    threshold_db,
    scan_width_hz,
    window_width_hz,
    show_window_details=False,
):
    """
    Scan one channel frequency.

    Returns:
        result: dictionary with channel scan information
    """

    available, window_results = scan_frequency_windows(
        sdr,
        freq_mhz,
        threshold_db,
        scan_width_hz,
        window_width_hz,
    )

    if show_window_details:
        print_window_report(freq_mhz, window_results)

    return {
        "channel_index": channel_index,
        "freq_mhz": freq_mhz,
        "available": available,
        "window_results": window_results,
    }


def scan_group(
    sdr,
    group_number,
    frequencies,
    threshold_db,
    scan_width_hz,
    window_width_hz,
    show_window_details=False,
):
    """
    Scan all channels inside one group.

    Returns:
        group_result: dictionary with group scan information
    """

    channel_results = []

    for channel_index, freq_mhz in enumerate(frequencies, start=1):
        channel_result = scan_channel(
            sdr,
            channel_index,
            freq_mhz,
            threshold_db,
            scan_width_hz,
            window_width_hz,
            show_window_details=show_window_details,
        )

        channel_results.append(channel_result)

    return {
        "group_number": group_number,
        "channel_results": channel_results,
    }


def get_available_channels(group_result):
    """
    Extract only the available channels from one group result.

    Returns:
        list of channel result dictionaries
    """

    available_channels = []

    for channel_result in group_result["channel_results"]:
        if channel_result["available"]:
            available_channels.append(channel_result)

    return available_channels


def count_available_channels(group_result):
    """
    Count how many channels are available in one group.
    """

    return len(get_available_channels(group_result))


def find_best_group(group_results):
    """
    Pick the group with the most available channels.

    Returns:
        best_group_result
    """

    best_group_result = None
    best_available_count = -1

    for group_result in group_results:
        available_count = count_available_channels(group_result)

        if available_count > best_available_count:
            best_available_count = available_count
            best_group_result = group_result

    return best_group_result


def print_channel_result(channel_result):
    """
    Print one scanned channel result.
    """

    channel_index = channel_result["channel_index"]
    freq_mhz = channel_result["freq_mhz"]
    available = channel_result["available"]

    if available:
        status = "free"
    else:
        status = "BUSY"

    print("  Channel", channel_index, "-", freq_mhz, "MHz:", status)


def print_group_result(group_result):
    """
    Print results for one group.
    """

    group_number = group_result["group_number"]

    print()
    print("Scanning Group", group_number)

    for channel_result in group_result["channel_results"]:
        print_channel_result(channel_result)

    available_count = count_available_channels(group_result)

    print("Group", group_number, "has", available_count, "available frequencies")


def scan_all_groups(
    sdr,
    threshold_db,
    scan_width_hz=400_000,
    window_width_hz=50_000,
    show_window_details=False,
):
    """
    Scan all LD Systems groups.

    Returns:
        group_results: list of group result dictionaries
    """

    group_results = []

    for group_number, frequencies in groups.items():
        group_result = scan_group(
            sdr,
            group_number,
            frequencies,
            threshold_db,
            scan_width_hz,
            window_width_hz,
            show_window_details=show_window_details,
        )

        print_group_result(group_result)

        group_results.append(group_result)

    return group_results


def print_final_results(best_group):
    """
    Print the final recommended group and frequencies.
    """
    best_available_channels = get_available_channels(best_group)

    print()
    print("===================================")
    print("Best group:", best_group["group_number"])
    print("Available channels in best group:")

    for channel_result in best_available_channels:
        print("Channel", channel_result["channel_index"], "-", channel_result["freq_mhz"], "MHz")


def main():
    """
    Main program.
    This is where the script starts doing actual work.
    """

    threshold_db = -67
    scan_width_hz = 400e3
    window_width_hz = 50e3
    show_window_details = False

    sdr = RtlSdr()

    try:
        sdr.sample_rate = 2.4e6
        sdr.gain = 28.0  

        group_results = scan_all_groups(
            sdr,
            threshold_db,
            scan_width_hz=scan_width_hz,
            window_width_hz=window_width_hz,
            show_window_details=show_window_details,
        )

        best_group_result = find_best_group(group_results)

        print_final_results(best_group_result)

    finally:
        sdr.close()
        

if __name__ == "__main__":
    main()