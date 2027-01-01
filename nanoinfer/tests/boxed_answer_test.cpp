#include "nanoinfer/signals/boxed_answer.h"

#include <gtest/gtest.h>

#include <vector>

namespace {

using nanoinfer::io::BraceToken;
using nanoinfer::io::BraceTokens;
using nanoinfer::signals::box_end;
using nanoinfer::signals::boxed_answer;
using Ids = std::vector<std::int32_t>;

// 1 "}", 2 "{", 3 "}}", 4 ")}", 5 "}{", 6 ")}."; any other token has no brace.
const BraceTokens kBraces = {{1, {-1, -1}},    {2, {0, 1}},  {3, {-2, -2}},
                             {4, {-1, -1, 4}}, {5, {-1, 0}}, {6, {-1, -1, 4}}};

TEST(BoxedAnswer, IsWhatComesBeforeTheFirstUnmatchedBrace) {
  EXPECT_EQ(boxed_answer(kBraces, Ids{9, 8, 1, 7, 1}), (Ids{9, 8}));
  EXPECT_EQ(box_end(kBraces, Ids{9, 8, 1, 7, 1}), 3u);
  // \\frac{1}{2}, closed by "}" or, with its own last brace, by "}}".
  EXPECT_EQ(boxed_answer(kBraces, Ids{9, 2, 8, 5, 7, 1, 1}), (Ids{9, 2, 8, 5, 7, 1}));
  EXPECT_EQ(boxed_answer(kBraces, Ids{9, 2, 8, 5, 7, 3}), (Ids{9, 2, 8, 5, 7}));
}

TEST(BoxedAnswer, KeepsAClosingTokenThatHoldsTextOfTheAnswer) {
  EXPECT_EQ(boxed_answer(kBraces, Ids{9, 4}), (Ids{9, 4}));
  EXPECT_EQ(boxed_answer(kBraces, Ids{9, 6}), (Ids{9, 4}));           // The same answer.
  EXPECT_EQ(boxed_answer(kBraces, Ids{2, 9, 4, 1}), (Ids{2, 9, 4}));  // Here it closes "{".
}

TEST(BoxedAnswer, IsEmptyIfTheBoxHoldsNothingOrNeverCloses) {
  EXPECT_EQ(boxed_answer(kBraces, Ids{1, 9}), Ids{});
  EXPECT_EQ(boxed_answer(kBraces, Ids{9, 2, 8, 1}), Ids{});
  EXPECT_EQ(box_end(kBraces, Ids{9, 2, 8, 1}), std::nullopt);
  EXPECT_EQ(boxed_answer(kBraces, Ids{}), Ids{});
}

}  // namespace
