//! pint's expression evaluator (`pint_eval.build_eval_tree`) over the
//! core's tokens, and the quantity it evaluates to as pint's
//! `parse_expression` computes it: names as quantities of one, numbers as
//! Python's, and pint's `Quantity` arithmetic between them.

use super::lex::{Op, Token};
use super::num::Num::{self, Int};
use super::registry::{self, Reads, Unit};
use super::terms::Terms;

/// The deepest pint nests operators (`_MAX_RECURSION_DEPTH`).
const DEEPEST: usize = 100;

/// A quantity: a magnitude, and units in pint's order.
#[derive(Clone, Debug)]
pub struct Quantity {
    pub magnitude: Num,
    pub units: Terms<Unit>,
}

/// A node of pint's tree: a token, an operator on one node, or an
/// operator (None for juxtaposition) between two.
enum Node {
    Leaf(usize),
    Unary(Op, Box<Node>),
    Binary(Box<Node>, Option<Op>, Box<Node>),
}

/// The operator a recursion was entered for, as `prev_op` names it.
#[derive(Clone, Copy, PartialEq)]
enum Prev {
    Start,
    Open,
    Unary,
    Implicit,
    Op(Op),
}

impl Prev {
    /// `_OP_PRIORITY.get(prev_op, -1)`.
    fn priority(self) -> i8 {
        match self {
            Prev::Start | Prev::Open => -1,
            Prev::Unary => 2,
            Prev::Implicit => 1,
            Prev::Op(op) => priority(op),
        }
    }
}

fn priority(op: Op) -> i8 {
    match op {
        Op::Pow => 3,
        Op::Mul | Op::Div => 1,
        Op::Minus => 0,
        Op::Open | Op::Close => -1,
    }
}

/// The quantity pint evaluates the tokens to; None where pint would raise,
/// warn, or reach a value the core leaves to it.
pub fn evaluate(tokens: &[Token], reads: &mut Reads) -> Option<Quantity> {
    let (tree, _) = build(tokens, 0, 0, Prev::Start)?;
    match eval(&tree, tokens, reads)? {
        Number(magnitude) => Some(Quantity {
            magnitude,
            units: Terms::default(),
        }),
        Q(q) => Some(q),
    }
}

/// `_build_eval_tree`, step for step: the tree from `index`, and where it
/// stopped.
fn build(tokens: &[Token], mut index: usize, depth: usize, prev: Prev) -> Option<(Node, usize)> {
    if depth > DEEPEST {
        return None;
    }
    let mut result: Option<Node> = None;
    loop {
        match &tokens[index] {
            Token::Op(Op::Close) => {
                return match prev {
                    Prev::Start => None,
                    Prev::Open => Some((result?, index)),
                    _ => Some((result?, index - 1)),
                };
            }
            Token::Op(Op::Open) => {
                let (right, at) = build(tokens, index + 1, 0, Prev::Open)?;
                index = at;
                if !matches!(tokens[index], Token::Op(Op::Close)) {
                    return None;
                }
                result = Some(match result.take() {
                    Some(left) => Node::Binary(Box::new(left), None, Box::new(right)),
                    None => right,
                });
            }
            Token::Op(op) => match result.take() {
                Some(left) => {
                    if priority(*op) <= prev.priority() && *op != Op::Pow {
                        return Some((left, index - 1));
                    }
                    let (right, at) = build(tokens, index + 1, depth + 1, Prev::Op(*op))?;
                    index = at;
                    result = Some(Node::Binary(Box::new(left), Some(*op), Box::new(right)));
                }
                None => {
                    let (right, at) = build(tokens, index + 1, depth + 1, Prev::Unary)?;
                    index = at;
                    result = Some(Node::Unary(*op, Box::new(right)));
                }
            },
            Token::Name(_) | Token::Number(_) => match result.take() {
                Some(left) => {
                    if 1 <= prev.priority() {
                        return Some((left, index - 1));
                    }
                    let (right, at) = build(tokens, index, depth + 1, Prev::Implicit)?;
                    index = at;
                    result = Some(Node::Binary(Box::new(left), None, Box::new(right)));
                }
                None => result = Some(Node::Leaf(index)),
            },
            Token::End => {}
        }
        if matches!(tokens[index], Token::End) {
            return (prev != Prev::Open).then_some((result?, index));
        }
        if index + 1 >= tokens.len() {
            return None;
        }
        index += 1;
    }
}

/// A value as pint's evaluation holds it: a Python number or a quantity.
enum Value {
    Number(Num),
    Quantity(Quantity),
}

use Value::{Number, Quantity as Q};

fn quantity(magnitude: Num, units: Terms<Unit>) -> Value {
    Q(Quantity { magnitude, units })
}

/// `EvalTreeNode.evaluate`, left before right.
fn eval(node: &Node, tokens: &[Token], reads: &mut Reads) -> Option<Value> {
    match node {
        Node::Leaf(i) => leaf(&tokens[*i], reads),
        Node::Unary(Op::Minus, x) => mul(eval(x, tokens, reads)?, Number(Int(-1))),
        Node::Unary(..) => None,
        Node::Binary(left, op, right) => {
            let (a, b) = (eval(left, tokens, reads)?, eval(right, tokens, reads)?);
            match op {
                None => implicit(a, b),
                Some(Op::Mul) => mul(a, b),
                Some(Op::Div) => div(a, b),
                Some(Op::Pow) => pow(a, b),
                Some(_) => None,
            }
        }
    }
}

/// `_eval_token`: a name as a quantity of one of its unit, a number as
/// Python's.
fn leaf(token: &Token, reads: &mut Reads) -> Option<Value> {
    match token {
        Token::Name(name) if name == "dimensionless" => Some(quantity(Int(1), Terms::default())),
        Token::Name(name) => {
            let lower = name.to_lowercase();
            if ["inf", "infinity", "nan"].contains(&lower.as_str()) {
                return None;
            }
            Some(quantity(Int(1), Terms::one(registry::unit(name, reads)?)))
        }
        Token::Number(n) => Some(Number(*n)),
        _ => None,
    }
}

/// `*`: magnitudes multiplied, units combined.
fn mul(a: Value, b: Value) -> Option<Value> {
    Some(match (a, b) {
        (Q(a), Q(b)) => quantity(a.magnitude.mul(b.magnitude)?, a.units.mul(&b.units)?),
        (Q(q), Number(n)) | (Number(n), Q(q)) => quantity(q.magnitude.mul(n)?, q.units),
        (Number(a), Number(b)) => Number(a.mul(b)?),
    })
}

/// Juxtaposition (`_eval_implicit_mul`): a number before a quantity
/// takes its units alone, where pint warns unless its magnitude is one.
fn implicit(a: Value, b: Value) -> Option<Value> {
    match (a, b) {
        (Number(n), Q(q)) => q.magnitude.same(Int(1)).then(|| quantity(n, q.units)),
        (a, b) => mul(a, b),
    }
}

/// `/`: magnitudes divided as floats, units divided.
fn div(a: Value, b: Value) -> Option<Value> {
    Some(match (a, b) {
        (Q(a), Q(b)) => quantity(a.magnitude.div(b.magnitude)?, a.units.div(&b.units)?),
        (Q(q), Number(n)) => quantity(q.magnitude.div(n)?, q.units),
        (Number(n), Q(q)) => quantity(n.div(q.magnitude)?, q.units.pow(Int(-1))?),
        (Number(a), Number(b)) => Number(a.div(b)?),
    })
}

/// `**`: a quantity to a number's power, as `PlainQuantity.__pow__`.
fn pow(a: Value, b: Value) -> Option<Value> {
    match (a, b) {
        (Q(q), Number(e)) if e.same(Int(1)) => Some(Q(q)),
        (Q(q), Number(e)) if e.is_zero() => {
            Some(quantity(q.magnitude.pow(Int(0))?, Terms::default()))
        }
        (Q(q), Number(e)) => Some(quantity(q.magnitude.pow(e)?, q.units.pow(e)?)),
        (Number(a), Number(b)) => Some(Number(a.pow(b)?)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::lex::tokens;
    use super::*;

    fn read(text: &str) -> Option<(String, Vec<(String, String)>)> {
        let q = evaluate(&tokens(text)?, &mut Reads::default())?;
        let units = q
            .units
            .0
            .iter()
            .map(|(u, e)| (u.name().into_owned(), e.repr()));
        Some((q.magnitude.repr(), units.collect()))
    }

    fn pairs(terms: &[(&str, &str)]) -> Vec<(String, String)> {
        terms
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect()
    }

    #[test]
    fn pints_precedence() {
        // left to right at one priority, juxtaposition among them
        let ms = pairs(&[("meter", "1")]);
        assert_eq!(read("m/s s"), Some(("1.0".into(), ms.clone())));
        // a parenthesis after an operand binds to it before the operator
        let msh = pairs(&[("meter", "1"), ("second", "-1"), ("hertz", "-1")]);
        assert_eq!(read("m/s (Hz)"), Some(("1.0".into(), msh)));
        assert_eq!(
            read("m**2**3"),
            Some(("1".into(), pairs(&[("meter", "8")])))
        );
        assert_eq!(
            read("1/s"),
            Some(("1.0".into(), pairs(&[("second", "-1")])))
        );
        assert_eq!(read("m^0.5").unwrap().1, pairs(&[("meter", "0.5")]));
        assert_eq!(
            read("m**-1 s").unwrap().1,
            pairs(&[("meter", "-1"), ("second", "1")])
        );
        assert_eq!(read("dimensionless"), Some(("1".into(), vec![])));
        assert_eq!(read("2 m").unwrap().0, "2");
    }

    #[test]
    fn errors_are_pints() {
        for text in [
            "", "()", "m)", "(m", "* m", "m -", "m - s", "inf m", "2 (3 m)", "m ** s",
        ] {
            assert!(read(text).is_none(), "{text}");
        }
    }
}
