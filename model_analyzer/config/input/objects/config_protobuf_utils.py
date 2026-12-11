#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from google.protobuf.descriptor import FieldDescriptor

from model_analyzer.model_analyzer_exceptions import TritonModelAnalyzerException


def is_protobuf_field_repeated(field):
    """
    Check whether the protobuf field is a repeated field.

    protobuf 7.x removed ``FieldDescriptor.label``; ``is_repeated`` is available
    from protobuf 6.31 onwards. Older releases only provide ``label``.

    Parameters
    ----------
    field : google.protobuf.descriptor.FieldDescriptor
        The protobuf field descriptor

    Returns
    -------
    bool
        True if the field is a repeated field.
    """

    is_repeated = getattr(field, "is_repeated", None)
    if is_repeated is not None:
        return bool(is_repeated)
    return field.label == FieldDescriptor.LABEL_REPEATED


def is_protobuf_type_primitive(protobuf_type):
    """
    Check whether the protobuf type is primitive (i.e. not Message).

    Parameters
    ----------
    protobuf_type : int
        Protobuf type

    Returns
    -------
    bool
        True if the protobuf type is a primitive.
    """

    if protobuf_type == FieldDescriptor.TYPE_BOOL:
        return True
    elif protobuf_type == FieldDescriptor.TYPE_DOUBLE:
        return True
    elif protobuf_type == FieldDescriptor.TYPE_FLOAT:
        return True
    elif protobuf_type == FieldDescriptor.TYPE_INT32:
        return True
    elif protobuf_type == FieldDescriptor.TYPE_INT64:
        return True
    elif protobuf_type == FieldDescriptor.TYPE_STRING:
        return True
    elif protobuf_type == FieldDescriptor.TYPE_UINT32:
        return True
    elif protobuf_type == FieldDescriptor.TYPE_UINT64:
        return True
    else:
        return False


def protobuf_to_config_type(protobuf_type):
    """
    Map the protobuf type to the Python types.

    Parameters
    ----------
    protobuf_type : int
        The protobuf type to be mapped.

    Returns
    -------
    type or bool
        The equivalent Python type for the protobuf type. If the type is not
        supported, it will return False.

    Raises
    ------
    TritonModelAnalyzerException
        If the protobuf_type is not a primitive type, this exception will be
        raised.
    """

    if not is_protobuf_type_primitive(protobuf_type):
        raise TritonModelAnalyzerException()

    # TODO: Is using int for INT32 and INT64 ok? Similarly for UINT32, UINT64,
    # FLOAT, DOUBLE.
    if protobuf_type == FieldDescriptor.TYPE_BOOL:
        return bool
    elif protobuf_type == FieldDescriptor.TYPE_DOUBLE:
        return float
    elif protobuf_type == FieldDescriptor.TYPE_FLOAT:
        return float
    elif protobuf_type == FieldDescriptor.TYPE_INT32:
        return int
    elif protobuf_type == FieldDescriptor.TYPE_INT64:
        return int
    elif protobuf_type == FieldDescriptor.TYPE_STRING:
        return str
    elif protobuf_type == FieldDescriptor.TYPE_UINT32:
        return int
    elif protobuf_type == FieldDescriptor.TYPE_UINT64:
        return int
    else:
        return False
