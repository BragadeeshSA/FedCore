// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;
/// FedCore settlement: day-ahead price commitment, Merkle-sum bill root, claims and bill challenges.
/// Units: energy in Wh, prices in micro-rupee per Wh (5.80 INR/kWh = 5800), money in micro-rupee.
contract FedCore {
    uint256 constant T = 24;
    struct Member { address wallet; address meter; uint32 firmW; uint32 shareBps; }
    struct Day { bytes32 lamHash; bytes32 sched; bytes32 terms; bytes32 root; uint128 debit; uint128 credit; uint64 postedAt; bool committed; bool voided; bool paid; uint8 tries; bytes32 supplier; }
    uint8 constant MAX_TRIES = 3;
    address public immutable operator; address public immutable discom; address public immutable ipp;
    uint64 public immutable window;
    uint32 public count; int64 public immutable px; int64 public immutable sigma; int64 public immutable r;
    bytes32 public immutable tariffHash;
    mapping(uint256 => Member) public members;
    mapping(uint256 => Day) public dayOf;
    mapping(address => int256) public balance;
    mapping(uint256 => mapping(uint256 => uint256)) private claimed;
    mapping(uint256 => bytes32) public modelHash;
    event ModelCommitted(uint256 indexed round, bytes32 hash); event Committed(uint256 indexed day, bytes32 terms);
    event Settled(uint256 indexed day, bytes32 root, uint256 debit, uint256 credit); event Voided(uint256 indexed day, uint256 member); event Fallback(uint256 indexed day);
    error NotOperator(); error PriceOutOfBounds(uint256 hour); error PenaltyOutOfBounds(uint256 hour); error Unbalanced(); error BadProof(); error AlreadyClaimed(); error Closed(); error BadSignature(); error BillCorrect(); error BadTerms(); error State();
    modifier onlyOp() { if (msg.sender != operator) revert NotOperator(); _; }
    /// pen[t] is the rate for aggravating deviations: the effective rate rh under the dividend rule, rh|D|/a under the proportional rule
    struct Record { int64[24] q; int64[24] e; bytes32[] qsib; uint8 v; bytes32 r; bytes32 s; }
    struct Terms { int64[24] lam; int64[24] pen; uint32 longMask; int64 rentK; int64 rentPerKW; uint128 pool; }
    constructor(address d, address i, uint64 w, int64[24] memory pG, int64 px_, int64 sigma_, int64 r_) {
        operator = msg.sender; discom = d; ipp = i; window = w; px = px_; sigma = sigma_; r = r_; tariffHash = keccak256(abi.encode(pG));
    }
    function register(address wallet, address meter, uint32 firmW, uint32 shareBps) external onlyOp { members[count++] = Member(wallet, meter, firmW, shareBps); }
    function commitModel(uint256 round, bytes32 h) external onlyOp { if (modelHash[round] != 0) revert State(); modelHash[round] = h; emit ModelCommitted(round, h); }
    /// prices are bound-checked (Lemma 1) before delivery and fixed by hash, together with the root of the members' schedules
    function commitDay(uint256 day, int64[24] calldata lam, int64[24] calldata pG, bytes32 sched) external onlyOp {
        Day storage d = dayOf[day]; if (d.committed) revert State();
        if (keccak256(abi.encode(pG)) != tariffHash) revert BadTerms();
        for (uint256 t; t < T; ++t) if (lam[t] < px || lam[t] > pG[t] + sigma) revert PriceOutOfBounds(t);
        d.lamHash = keccak256(abi.encode(lam)); d.sched = sched; d.committed = true; emit Committed(day, d.lamHash);
    }
    /// a voided day can be settled again, at most MAX_TRIES times. Bills enter as a Merkle-sum root; debits and credits are separate non-negative sums, so nothing can be hidden by sign
    function settle(uint256 day, Terms calldata m, int64[24] calldata pG, bytes32 root, uint128 debit, uint128 credit, uint128 toDiscom, uint128 toIpp, uint128 fromDiscom) external onlyOp {
        Day storage d = dayOf[day]; if (!d.committed || (d.postedAt != 0 && !d.voided) || d.tries >= MAX_TRIES) revert State();
        if (keccak256(abi.encode(m.lam)) != d.lamHash || keccak256(abi.encode(pG)) != tariffHash) revert BadTerms();
        if (uint256(debit) + fromDiscom != uint256(credit) + toDiscom + toIpp) revert Unbalanced();
        for (uint256 t; t < T; ++t) {                                          // Lemma 2: r plus the largest gap between the price and a real tariff
            int64 up = pG[t] + sigma - m.lam[t]; int64 dn = m.lam[t] - px; if (m.pen[t] < 0 || m.pen[t] > r + (up > dn ? up : dn)) revert PenaltyOutOfBounds(t);
        }
        d.voided = false; ++d.tries;
        d.terms = keccak256(abi.encode(m)); d.root = root; d.debit = debit; d.credit = credit; d.postedAt = uint64(block.timestamp);
        d.supplier = keccak256(abi.encode(toDiscom, toIpp, fromDiscom));
        emit Settled(day, root, debit, credit);
    }
    /// suppliers are credited only after the challenge window, so a voided day moves no money
    function paySuppliers(uint256 day, uint128 toDiscom, uint128 toIpp, uint128 fromDiscom) external {
        Day storage d = dayOf[day]; if (d.postedAt == 0 || d.voided || d.paid || block.timestamp < d.postedAt + window) revert Closed();
        if (keccak256(abi.encode(toDiscom, toIpp, fromDiscom)) != d.supplier) revert BadTerms();
        d.paid = true; balance[discom] += int256(uint256(toDiscom)) - int256(uint256(fromDiscom)); balance[ipp] += int256(uint256(toIpp));
    }
    function _leaf(uint256 i, int256 bill) internal pure returns (bytes32 h, uint256 deb, uint256 cre) {
        if (bill >= 0) deb = uint256(bill); else cre = uint256(-bill); h = keccak256(abi.encode(i, deb, cre));
    }
    function _verify(Day storage d, uint256 i, int256 bill, bytes32[] calldata sib, uint128[2][] calldata sum) internal view {
        (bytes32 h, uint256 a, uint256 b) = _leaf(i, bill); uint256 k = i;
        for (uint256 j; j < sib.length; ++j) {
            uint256 a2 = a + sum[j][0]; uint256 b2 = b + sum[j][1];
            h = k & 1 == 0 ? keccak256(abi.encode(h, a, b, sib[j], sum[j][0], sum[j][1])) : keccak256(abi.encode(sib[j], sum[j][0], sum[j][1], h, a, b));
            a = a2; b = b2; k >>= 1;
        }
        if (h != d.root || a != d.debit || b != d.credit || k != 0) revert BadProof();
    }
    function claim(uint256 day, uint256 i, int256 bill, bytes32[] calldata sib, uint128[2][] calldata sum) external {
        Day storage d = dayOf[day]; if (d.postedAt == 0 || d.voided || block.timestamp < d.postedAt + window) revert Closed();
        if (claimed[day][i >> 8] >> (i & 255) & 1 == 1) revert AlreadyClaimed(); _verify(d, i, bill, sib, sum);
        claimed[day][i >> 8] |= 1 << (i & 255); balance[members[i].wallet] -= bill;
    }
    function billOf(Terms calldata m, int64[24] calldata q, int64[24] calldata dev, uint256 firmW, uint256 shareBps) external pure returns (int256) { return _bill(m, q, dev, firmW, shareBps); }
    function _bill(Terms calldata m, int64[24] calldata q, int64[24] memory dev, uint256 firmW, uint256 shareBps) internal pure returns (int256 b) {
        for (uint256 t; t < T; ++t) {
            int256 l = m.lam[t]; b += l * q[t]; bool long_ = m.longMask >> t & 1 == 1; int256 v = dev[t];
            if (v != 0) {
                if ((v < 0) == long_) b += v * (long_ ? l - m.pen[t] : l + m.pen[t]);          // adds to the community's own deviation
                else b += v * l;
            }
        }
        b += m.rentK + int256(m.rentPerKW) * int256(firmW) / 1000 - int256(uint256(m.pool) * shareBps / 1e6);
    }
    function _inSchedule(bytes32 root, uint256 i, int64[24] calldata q, bytes32[] calldata sib) internal pure returns (bool) {
        bytes32 h = keccak256(abi.encode(i, q)); uint256 k = i;
        for (uint256 j; j < sib.length; ++j) { h = k & 1 == 0 ? keccak256(abi.encode(h, sib[j])) : keccak256(abi.encode(sib[j], h)); k >>= 1; }
        return h == root && k == 0;
    }
    /// after MAX_TRIES wrong settlements anyone can close the day: no money moves here and suppliers bill members at the public tariff
    function closeDay(uint256 day) external { Day storage d = dayOf[day]; if (!d.voided || d.tries < MAX_TRIES) revert State(); d.paid = true; emit Fallback(day); }
    /// q is proved against the schedule root committed before delivery; the meter signs only what it measured, the realised net energy e. A mismatch voids the day
    function challenge(uint256 day, uint256 i, int256 bill, bytes32[] calldata sib, uint128[2][] calldata sum, Terms calldata m, Record calldata z) external {
        Day storage d = dayOf[day]; if (d.postedAt == 0 || d.voided || block.timestamp >= d.postedAt + window) revert Closed();
        if (keccak256(abi.encode(m)) != d.terms) revert BadTerms();
        _verify(d, i, bill, sib, sum); Member storage mb = members[i];
        if (ecrecover(keccak256(abi.encode(address(this), block.chainid, day, i, z.e)), z.v, z.r, z.s) != mb.meter) revert BadSignature();
        if (!_inSchedule(d.sched, i, z.q, z.qsib)) revert BadProof();
        int64[24] memory dev; for (uint256 t; t < T; ++t) dev[t] = z.e[t] - z.q[t];
        int256 x = _bill(m, z.q, dev, mb.firmW, mb.shareBps) - bill; if (x < 100 && x > -100) revert BillCorrect();   // rounding tolerance 100 micro-rupee
        d.voided = true; emit Voided(day, i);
    }
}
/// baseline: every bill is written to storage by the operator
contract Direct {
    mapping(address => int256) public balance; mapping(uint256 => mapping(uint256 => int256)) public billOf; address immutable op; constructor() { op = msg.sender; }
    function settle(uint256 day, address[] calldata w, int256[] calldata bill) external { require(msg.sender == op); for (uint256 i; i < w.length; ++i) { billOf[day][i] = bill[i]; balance[w[i]] -= bill[i]; } }
}
