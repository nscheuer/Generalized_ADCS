use crate::philox::philox4x32;

// Random123, tests/kat_vectors, Philox4x32-10 (lines 26-28).
// https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors#L26-L28
#[test]
fn published_counters_and_keys() {
    assert_eq!(
        philox4x32(0, 0, 0, 0),
        [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
    );
    assert_eq!(
        philox4x32(u64::MAX, u64::MAX, u32::MAX, u32::MAX),
        [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
    );
    assert_eq!(
        philox4x32(
            0x299f31d0a4093822,
            0x85a308d3243f6a88,
            0x13198a2e,
            0x03707344
        ),
        [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
    );
}
