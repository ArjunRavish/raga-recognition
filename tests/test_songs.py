from pathlib import Path

import pytest

from ragarec.recordings import Recording
from ragarec.songs import compare, find_matches, group_songs, read_corrections


def recording(title, raga="Tōḍi", artist="A"):
    return Recording(raga, raga, artist, "Live", title, Path())


@pytest.mark.parametrize("first, second", [
    ("Mamava_Karunaya", "Maamava_Karunaya"),
    ("Tyagaraja_Palayasumam", "Thyagaraja_Palayasumam"),
    ("Vidulaku", "Vidulaku_Mrokkeda"),
    ("Daritapu", "Daridaapuleka"),
    ("Angarakam", "Angaraka_Ashrayamyaham"),
    ("Karpagame", "Adum_Mayilai_-_Karpagame"),
    ("Sami_Daya_Juda", "Sami_Daya_Juda_-_Varnam"),
])
def test_versions_of_a_song_match(first, second):
    assert compare(first, second)[1] != "different"
    assert compare(first, second) == compare(second, first)


@pytest.mark.parametrize("first, second", [
    ("Enadu_Manam", "Dinamani_Vamsha"),
    ("Muruga_Muruga", "Muruga_Muzhumadi"),
    ("Emanine", "Enta_ninne"),
    ("Ragam_Tanam_Pallavi", "Tillana"),
])
def test_different_songs_do_not_match(first, second):
    assert compare(first, second)[1] == "different"


def test_chained_matches_share_one_song():
    recordings = [recording(t) for t in ("Eppadi_Manam", "Eppadimanam",
                                         "Eppadi_Manam_Thunindhadho", "Raghuveera")]
    songs = group_songs(recordings, find_matches(recordings))
    assert len(set(songs[:3])) == 1
    assert songs[3] != songs[0]


def test_same_title_in_another_raga_is_another_song():
    recordings = [recording("Kamakshi", "Bhairavi"), recording("Kamakshi", "Varāḷi")]
    assert len(set(group_songs(recordings, find_matches(recordings)))) == 2


def test_corrections_override_the_rule(tmp_path):
    path = tmp_path / "corrections.csv"
    path.write_text("raga,first,second,same_song\nTōḍi,Deva_Deva,Deva_Deva_Jagadeesha,no\n",
                    encoding="utf-8")
    recordings = [recording("Deva_Deva"), recording("Deva_Deva_Jagadeesha")]
    assert len(set(group_songs(recordings, find_matches(recordings)))) == 1
    fixed = find_matches(recordings, read_corrections(path))
    assert len(set(group_songs(recordings, fixed))) == 2


def test_correction_for_an_unknown_title_is_refused():
    with pytest.raises(ValueError):
        find_matches([recording("A_Song")], {("Tōḍi", frozenset(("A_Song", "Typo"))): True})
