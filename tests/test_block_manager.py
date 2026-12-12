import pytest

from fasterserve.cache.block_manager import BlockManager, OutOfBlocks


def test_allocate_grow_truncate_free():
    bm = BlockManager(num_blocks=8, block_size=4)
    bm.ensure(0, 5)  # 2 blocks
    assert len(bm.block_table(0)) == 2 and bm.num_free_blocks == 6
    bm.ensure(0, 8)  # still 2 blocks
    assert len(bm.block_table(0)) == 2
    bm.ensure(0, 9)
    assert len(bm.block_table(0)) == 3
    t = bm.block_table(0)
    assert bm.slot(0, 0) == t[0] * 4 and bm.slot(0, 6) == t[1] * 4 + 2
    bm.truncate(0, 4)
    assert len(bm.block_table(0)) == 1 and bm.num_free_blocks == 7
    bm.free(0)
    assert bm.num_free_blocks == 8


def test_out_of_blocks_and_reuse():
    bm = BlockManager(num_blocks=3, block_size=2)
    bm.ensure(1, 6)
    assert not bm.can_fit(2, 1)
    with pytest.raises(OutOfBlocks):
        bm.ensure(2, 1)
    bm.free(1)
    bm.ensure(2, 6)
    assert sorted(bm.block_table(2)) == [0, 1, 2]
